# Upstream Models, Assets & Licenses

- **Base Speech Model:** openai/whisper-large-v3 (1.54B parameters, 32 encoder + 32 decoder layers, 100 languages), distributed under Apache License 2.0 (https://huggingface.co/openai/whisper-large-v3).
- **Embedded Assets:** `mel_filters.npz` and `multilingual.tiktoken` from OpenAI Whisper (MIT License).
- **Derivative Weights, Container Format & Standalone Runtimes (`whisper_large_v3_cuckoo.sph`, Metal/MLX, CUDA C++17, CUDA/Triton, C++17 CPU):** Licensed under **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**
- **Evaluation Corpora & Baselines:**
  - `hf-audio/open-asr-leaderboard`: LibriSpeech `test-clean` (2,620 clips, CC-BY 4.0) & `test-other` (2,939 clips, CC-BY 4.0), Earnings-22 `test` (2,741 clips, CC-BY-SA 4.0), VoxPopuli `test` (1,842 clips, CC0), and AMI-Cleaned `test` (7,805 clips, CC-BY 4.0), evaluated against `mlx-community/whisper-large-v3-mlx` (16-bit FP16) and `mlx-community/whisper-large-v3-4bit` on identical Apple M1 Max hardware.
  - `distil-whisper/meanwhile`: Long-form benchmark (`test`, 64 continuous clips >30s, >1h speech), evaluated across 16-bit FP16, 4-bit MLX, Cuckoo MLX, and native CUDA C++17.
  - `google/fleurs`: Full multilingual test splits across DE (862), ES (908), FR (676), ZH (945), and JA (650) totaling 4,041 recordings (CC-BY 4.0).
  - Server x86_64 AVX2 pure-CPU baseline against whisper.cpp (Q4_0 and F16, MIT License) and NVIDIA Tesla T4 CUDA comparisons against openai/whisper-large-v3 (PyTorch FP16), whisper.cpp CUDA (Q4_0 and F16), and bitsandbytes 4-bit NF4.
