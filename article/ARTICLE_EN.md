# Whisper-Large-v3 Cuckoo 4-8-8 (5.0 bpw): Single-File Spherical Build for GPU and Pure CPU

**Author:** Igor M. Zhuk ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388))  
**Release Date:** December 11, 2026 (Updated December 27, 2026 for Cuckoo Runtime v0.2.3)  
**Document:** Main Whisper-Large-v3 Cuckoo release article (compression design, full 22,052-clip ASR benchmarks, memory and speed across GPU and CPU)  
**Format Specification:** [SPH_V30_WHISPER_SPEC.md](../docs/SPH_V30_WHISPER_SPEC.md) · **Русская версия:** [ARTICLE_RU.md](ARTICLE_RU.md)  
**Repositories & DOI:** [GitHub: Nondual-Observer/whisper-large-v3-cuckoo](https://github.com/Nondual-Observer/whisper-large-v3-cuckoo) · [Hugging Face: Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) · [Zenodo DOI: 10.5281/zenodo.25117205](https://doi.org/10.5281/zenodo.25117205)  
**Theoretical Foundation (DOT):** *Distinction Observable Theory* ([Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643))  
**Patent Applications (FIPS, RU):** No. 2026137954, No. 2026137952, No. 2026138012, No. 2026138010, No. 2026138007.

---

## 1. Introduction

OpenAI Whisper-Large-v3 [Radford et al., 2023] remains the open baseline for local speech transcription. Its original 16-bit release consumes 4 to 9 GB of memory, leaving tight headroom on laptops and mainstream GPUs alongside a text model. Standard 4-bit quantization reduces weights to 1 – 2 GB, yet degrades under background noise, loops more often on spontaneous dialogue, and lags behind live speech on a single CPU core.

This release packs the full 100-language Whisper model into one standalone 4-bit container without fine-tuning or external calibration corpora. The target build outperforms uniform 4-bit quantization in accuracy and loop stability across complete open splits, keeps runtime memory flat without graph cache bloat, and speeds up decoding on both GPUs and standard CPUs.

We evaluated three assemblies across three hardware environments: Apple Silicon (Apple M1 Max, Metal), CUDA (NVIDIA Tesla T4), and CPU x86 (one physical core of an AMD EPYC 7B12 server processor with AVX2, no GPU).

- **16-bit:** original 16-bit OpenAI Whisper-Large-v3
  (mlx-whisper FP16 on Apple Silicon, PyTorch FP16 and whisper.cpp F16 on CUDA, whisper.cpp F16 on CPU x86);
- **4-bit:** standard 4-bit quantization
  (mlx-whisper 4-bit on Apple Silicon, NF4 and whisper.cpp Q4_0 on CUDA, whisper.cpp Q4_0 on CPU x86);
- **Cuckoo 4-8-8 (5.0 bpw):** spherical assembly in a single `.sph` file at 5.02 bpw total
  (unified Cuckoo Runtime v0.2.3 for single-clip Metal, CUDA, and CPU; standalone batched CUDA C++17 v1.4.0-pre for Open ASR sweeps; multi-clip GPU batching B = 128 – 256 is being ported into unified `cuckoo-runtime` for the next release).

**Summary of Verified Results:**

1. **Memory Footprint and File Size Without Bloat.** At 0.90 GB on disk and in native GPU/CPU footprints, Cuckoo matches standard 4-bit while staying three times smaller than 16-bit. Direct quantized execution prevents cache growth across long sessions: pure Apple Silicon GPU memory stays at 1.20 – 1.24 GB vs. 6.66 GB for 16-bit and up to 2.77 GB for 4-bit, native CUDA C++17 fits in 1.41 GB VRAM vs. 3.53 – 9.30 GB for 16-bit, and one CPU x86 core stays at 1.16 GB host RAM.
2. **Relative Speedup Over Baselines.** On CUDA, the native C++17 engine runs 3.8x faster than 16-bit and 2.8x faster than 4-bit, while the Python runtime beats both Python baselines by 7x with near-instant startup. On Apple Silicon, Cuckoo is 23% faster than 16-bit and up to 19% faster than 4-bit across short clips and full English splits, and on a single CPU x86 core it runs 4.3x faster than 16-bit and 2.4x faster than 4-bit.
3. **Full Benchmarks Across 22,052 Clips.** On long-form Meanwhile audio, Cuckoo holds parity with 16-bit at zero loops while making 21% fewer errors than 4-bit. On noisy LibriSpeech test-other it cuts total errors by 11 – 12% vs. both baselines and halves spurious insertions, while on Earnings-22 calls it reduces repetition loops 4 – 7x with lower overall WER. Zero ceiling cutoffs occurred across all 11 complete splits.

---

## 2. Architecture and Long-Form Audio Handling

Cuckoo bundles model weights, normalization statistics, mel filterbanks, and the multilingual vocabulary inside one `.sph` file. Accuracy on noise and long recordings rests on four mechanisms.

![Whisper-Large-v3 Model Specifications (EN)](../cards/card_whisper_cuckoo_01_specs_en.png)

*Fig. 1. Specification comparison of 16-bit, standard 4-bit quantization, and Cuckoo (SPH 4-bit).*

1. **Row Orthogonal Alignment and Protection of 12 Sensitive Blocks.** Before quantization, weight matrix rows pass through a fast Walsh-Hadamard transform (FWHT-64) so rare large weights do not skew the entire row scale. Around 83% of linear layers use 4-bit spherical codes, while 12 critical blocks (8 encoder and 4 decoder blocks), selected without touching evaluation datasets, remain in 8-bit precision.
2. **Direct Multiply Without 16-Bit Unpacking.** Engines on Metal, CUDA, and C++17 multiply packed 4-bit tables directly in place with zero 16-bit weight expansion. The CPU x86 executable requires no Python runtime and scales threads with `-t`.
3. **Skipping Trailing Silence Padding on Short Clips.** Whisper's encoder expects 30-second windows, yet on short utterances Cuckoo skips empty trailing silence frames after speech ends (automatically disabled on full windows or overridden via an optional full-window CLI switch).
4. **Sequential 30-Second Timestamp Seek Loop.** Recordings over 30 seconds advance by the last decoded timestamp with temperature fallback on repetition or low confidence instead of hard 30-second slicing. Residual tails under 0.2 s at clip end are skipped so the step difference between 0.02 s timestamps and 0.01 s mel frames never triggers phantom empty-window hallucinations.

Full binary layout rules are documented in the [container specification](../docs/SPH_V30_WHISPER_SPEC.md).

---

## 3. Full Speech Recognition Benchmarks

Standard 4-bit quantization degrades fastest on noisy, accented, and long recordings, where missing consonants trigger word deletions or runaway phrase repetition loops. We evaluated all 100% splits covering 22,052 real audio recordings (43.8 hours of speech) from Open ASR and five languages of FLEURS using greedy decoding (beam = 1, cross-window prompt transfer disabled) and official Whisper text normalizers.

Three representative full benchmarks covering distinct failure modes were measured head-to-head across all three builds (16-bit, 4-bit, and Cuckoo) on the identical Apple Silicon hardware: continuous long-form speech over 30 seconds (Meanwhile), noisy accented books (LibriSpeech test-other), and difficult corporate conference calls (Earnings-22).

On long-form Meanwhile audio, preserving exact 30-second window transitions and preventing word deletions are decisive. Sequential timestamp seeking combined with protected sensitive blocks keeps Cuckoo equal to 16-bit at 5.17% vs. 5.20% WER with identical 1.04% deletions and zero loops, while 4-bit rises to 1.54% deletions and one loop.

![Meanwhile: Long-Form Audio >30s (EN)](../cards/card_whisper_cuckoo_05a_meanwhile_en.png)

*Fig. 2. Full Meanwhile benchmark (64 continuous recordings >30s): Cuckoo matches 16-bit with zero loops on M1 Max, and CUDA C++17 reproduces 5.18% WER and zero loops roughly twice as fast as M1 Max.*

On noisy and accented LibriSpeech test-other recordings, row alignment and 8-bit protection lower total WER to 3.56% compared to 4.03% for 16-bit and 4.00% for 4-bit. The primary gain comes from cutting spurious word insertions more than in half: 0.39% vs. 0.90% for 16-bit and 0.74% for 4-bit, while decoding faster.

![LibriSpeech test-other: Noise and Accents (EN)](../cards/card_whisper_cuckoo_05b_ls_other_en.png)

*Fig. 3. Complete LibriSpeech test-other split (2,939 utterances): Cuckoo cuts insertion errors IER by more than half and beats both baselines on Apple M1 Max.*

On Earnings-22 financial conference calls, heavy corporate jargon, speaker overlap, and telephony distortion push quantized builds into repetition loops. Here Cuckoo improves over both 16-bit and 4-bit at 11.0% WER vs. 11.7% and 12.1%, lowers insertions to 2.4%, and suffers only one loop compared to four in 16-bit and seven in 4-bit.

![Earnings-22: Corporate Calls (EN)](../cards/card_whisper_cuckoo_05c_earnings22_en.png)

*Fig. 4. Complete Earnings-22 split (2,741 call segments): robustness against repetition loops and word insertions on challenging real-world audio (M1 Max, beam = 1).*

Remaining open datasets (clean LibriSpeech test-clean paired with 4-bit, European Parliament speech VoxPopuli, spontaneous meeting recordings AMI-Cleaned, and all five full FLEURS [Conneau et al., 2022] test splits with automatic language detection) are summarized below.

| Full Dataset (100% Split) | Cuckoo Error ↓ | Reference (4-bit / 16-bit) | Insertions IER ↓ | Speed (MLX, x RT) ↑ |
| :--- | :---: | :---: | :---: | :---: |
| LibriSpeech test-clean | **1.75%** | 2.05% (4-bit) | **0.17%** | 12.2x |
| VoxPopuli (EN) | **7.51%** | 8.61% (16-bit, HF) | 2.11% | 13.8x |
| AMI-Cleaned (EN) | 15.12% | **13.63%** (16-bit, HF) | 2.58% | 9.2x |
| FLEURS German (DE) | 6.04% | n/a | 2.61% | 16.2x |
| FLEURS Spanish (ES) | 4.28% | n/a | 1.94% | 15.3x |
| FLEURS French (FR) | 7.06% | n/a | 2.28% | 13.0x |
| FLEURS Chinese (ZH, CER) | 6.57% | n/a | 0.73% | 13.8x |
| FLEURS Japanese (JA, CER) | 4.77% | n/a | 0.62% | 14.4x |

*Notes: WER is reported for all alphabetic splits and CER for Chinese and Japanese across 100% splits (LibriSpeech test-clean 2,620, VoxPopuli 1,842, AMI-Cleaned 7,805, FLEURS DE 862, ES 908, FR 676, ZH 945, JA 650; 0 repetition loops on 7 splits and 1 loop on AMI-Cleaned). LibriSpeech test-clean was paired directly against 4-bit on M1 Max, where Cuckoo cut insertions threefold (0.17% vs. 0.51%). Official 16-bit references for VoxPopuli and AMI-Cleaned come from the Hugging Face Open ASR Leaderboard [Srivastav et al., 2025]. On Tesla T4, shared parity subsets of test-clean and test-other matched Metal within 0.04 pp. Zero ceiling cutoffs occurred across all 22,052 clips; on 50 synthetic silence/noise stress clips without speech, Whisper without external voice activity detection emits short isolated words (detailed in Section 5).*

---

## 4. Memory Footprint and Speed on GPU and CPU x86

Memory profiling separates unified memory systems (CPU x86 and Apple Silicon, where weights share address space with the host runtime) from discrete NVIDIA GPU memory.

![Runtime Memory on CPU and MLX Metal (EN)](../cards/card_whisper_cuckoo_02_memory_en.png)

*Fig. 5. Model weights on disk (bottom layer) and full active process footprint (top overlay) on one CPU x86 core and Apple Silicon (M1 Max).*

On Apple Silicon short clips, the total Cuckoo process takes 1.54 GB with 1.16 GB pure GPU allocation, compared to 4.11 GB for 16-bit and 2.14 GB for 4-bit. Across the multi-hour full benchmark suite, pure MLX memory stays between 1.20 and 1.24 GB with zero swap growth, whereas 4-bit reaches 1.70 GB and 16-bit climbs to 6.66 GB over extended runs. On a single CPU x86 core, the entire Cuckoo process including weights (0.90 GB) fits in 1.16 GB RAM vs. 3.34 GB for 16-bit and 1.29 GB for 4-bit.

On CUDA, peak VRAM depends sharply on runtime implementation: Python PyTorch expands working buffers to 9.30 GB VRAM (15.65 GB combined with host RAM), while native C++17 engines hold VRAM close to on-disk weight size.

![VRAM Usage in CUDA: Python and C++ (EN)](../cards/card_whisper_cuckoo_02b_memory_cuda_en.png)

*Fig. 6. Model weights and peak video memory (VRAM) on NVIDIA Tesla T4 for Python and native C++17 engines (measured via nvidia-smi).*

The native CUDA C++17 engine trims peak VRAM to 1.41 GB, 2.5x lower than 3.53 GB for C++ 16-bit and on par with 1.47 GB for C++ 4-bit. The Python Triton runtime fits in 1.66 GB VRAM and loads over 100x faster than 16-bit (0.86 s vs. 92.4 s), while C++17 loads in 0.49 s.

![GPU Speed Across MLX Metal, Python, and CUDA C++ (EN)](../cards/card_whisper_cuckoo_03_speed_gpu_en.png)

*Fig. 7. Short-clip transcription speed on Apple M1 Max (MLX Metal) and NVIDIA Tesla T4 (Python and CUDA C++17).*

On short clips in CUDA, native C++17 runs 3.8x faster than C++ 16-bit and 2.8x faster than C++ 4-bit. The Python Triton wrapper runs 7x faster than both Python baselines, and CUDA C++17 processes long-form Meanwhile audio twice as fast as the Apple Silicon engine. On Apple Silicon, Cuckoo runs 23% faster than 16-bit and 19% faster than 4-bit on short clips, keeping a 9 – 23% speed lead across full English splits.

![Pure CPU Speed on One Core (EN)](../cards/card_whisper_cuckoo_04_speed_cpu_en.png)

*Fig. 8. Single physical CPU x86 core speed (AMD EPYC 7B12, 2 threads) with seconds required per minute of speech.*

On a single physical CPU x86 core, Cuckoo runs 2.4x faster than standard 4-bit and 4.3x faster than 16-bit, processing one minute of speech in 120 s vs. 286 s and 516 s. Two physical cores surpass real-time speed without a GPU.

| Environment and Build | Cold Load, s ↓ | Process / VRAM Peak, GB ↓ | Short-Clip Speed, x RT ↑ |
| :--- | :---: | :---: | :---: |
| Apple Silicon · 16-bit | 0.91 | 4.11 | 10.2x |
| Apple Silicon · 4-bit | 0.53 | 2.14 | 10.5x |
| **Apple Silicon · Cuckoo (SPH 4-bit)** | **0.59** | **1.54** | **12.5x** |
| CUDA Python · 16-bit | 92.4 | 9.30 | 4.0x |
| CUDA Python · 4-bit | 16.0 | 1.36 | 4.0x |
| **CUDA Python · Cuckoo (SPH 4-bit)** | **0.86** | **1.66** | **28.0x** |
| CUDA C++17 · 16-bit | n/a | 3.53 | 8.2x |
| CUDA C++17 · 4-bit | n/a | 1.47 | 11.0x |
| **CUDA C++17 · Cuckoo (SPH 4-bit)** | **0.49** | **1.41** | **31.2x** |
| CPU x86 · 16-bit (1 core) | 12.5 | 3.34 | 0.12x |
| CPU x86 · 4-bit (1 core) | 0.60 | 1.29 | 0.21x |
| **CPU x86 · Cuckoo (SPH 4-bit, 1 core)** | **0.38** | **1.16** | **0.50x** |

*Conditions: isolated process benchmarks on shared audio recordings (beam = 1); full traces and hardware measurements are archived in [`self_reported_metrics.json`](../verification/self_reported_metrics.json).*

---

## 5. Limitations and Conclusion

This release carries four explicit limitations:

1. **Greedy single-path decoding (beam = 1).** Multi-beam search (beam = 5) improves rare proper nouns at the cost of higher memory and latency across every build.
2. **Independent windows without prompt carry-over or built-in VAD.** Long audio uses sequential timestamp seeking with prompt carry-over disabled (`condition_on_previous_text = False`). While preventing runaway text loops, continuous silent or noise-only streams benefit from an external voice activity detector such as Silero VAD.
3. **Very short noisy meeting utterances.** On AMI-Cleaned, where most utterances are under 5 seconds with speaker overlap and laughter, 4-bit Cuckoo trails the official 16-bit Open ASR reference by 1.5 pp, unlike longer utterances where Cuckoo holds parity or leads.
4. **Custom `.sph` container.** Standard third-party loaders do not open `.sph` weights directly; inference runs via `run_whisper.py`, `eval.py`, the C++17 CUDA library, or the CPU binary.

**Conclusion.** Whisper-Large-v3 Cuckoo compresses the full multilingual speech model into one 0.90 GB file, three times smaller than 16-bit and matching 4-bit in footprint. It surpasses standard 4-bit across all four complete paired benchmarks with 0% ceiling cutoffs across 22,052 clips, and beats 16-bit on noisy speech and Earnings-22 calls while matching it on long-form Meanwhile with zero loops. In CUDA, C++17 fits in 1.41 GB VRAM and runs 3.8x faster than 16-bit and 2.8x faster than 4-bit, while one CPU x86 core runs 2.4x faster than 4-bit.

### Integrity Verification and License

- Offline checksums and unit test suite: `python3 verification/verify_repo_integrity.py` and `python3 -m unittest discover -s tests -v`
- Reproducible Open ASR and FLEURS evaluation: `python3 eval.py`
- License: **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](../LICENSE)). **No patent license is granted for commercial use.**

| Artifact Field | Value |
| :--- | :--- |
| Filename | `whisper_large_v3_cuckoo.sph` |
| Exact Size | 0.90 GB (base-1024; 967,932,186 bytes) |
| SHA-256 | `36574025771f91932db6085b11e58cce48bcecfe617a57d3357ae8cc6bde9d84` |
| External Calibration Corpora | 0 (12-block selection from 3 short test clips) |

### References

1. Radford, A. et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision (Whisper)*. ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356). Base model: [openai/whisper-large-v3](https://huggingface.org/openai/whisper-large-v3).
2. Panayotov, V. et al. (2015). *Librispeech: An ASR Corpus Based on Public Domain Audio Books*. ICASSP 2015.
3. Conneau, A. et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*. IEEE SLT 2022. [arXiv:2205.12446](https://arxiv.org/abs/2205.12446).
4. Srivastav, V. et al. (2025). *Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
5. Gandhi, S. et al. (2023). *Distil-Whisper: Robust Knowledge Distillation via Large-Scale Pseudo Labelling* (Meanwhile Long-Form). [arXiv:2311.00430](https://arxiv.org/abs/2311.00430).
6. Zhuk, I. M. (2026). *Distinction Observable Theory (DOT), Volumes I and II*. [Hexagon Part I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Part II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643).
7. Zhuk, I. M. (2026). *Cuckoo v1: 4-Bit Spherical Build of Qwen3.5-9B*. Zenodo. [DOI: 10.5281/zenodo.24706353](https://doi.org/10.5281/zenodo.24706353).
