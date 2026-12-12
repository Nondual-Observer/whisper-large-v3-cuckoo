# SPH3V30 Self-Contained Whisper Container Specification

`whisper_large_v3_cuckoo.sph` uses the binary `SPH3V30` v3 layout so ONE file runs natively across Apple Silicon (MLX/Metal), NVIDIA GPUs (CUDA/Triton), and Pure CPU (`C++17 AVX2 / ARM64-NEON`) with zero Hugging Face weights or tokenizer sidecar files required.

## 1. File Header & Alignment
- Bytes `0..7`: Magic `"SPH3V30\0"` (8 bytes)
- Bytes `8..11`: Container version `uint32 = 3` (little-endian)
- Bytes `12..15`: Header JSON length `hdr_len` (`uint32`)
- Bytes `16..16+hdr_len-1`: UTF-8 JSON padded with ASCII spaces so `data_base = 16 + hdr_len` is 64-byte aligned (`(16 + hdr_len) % 64 == 0`).
- Every payload chunk is 64-byte aligned.

## 2. Linear Tensor Representations (`fwht_axis = 1`, `scale_group = 64`)
Before quantization along the input dimension (`C % 64 == 0`), every 64-element block is rotated by the orthonormal 64x64 Walsh-Hadamard transform `H64` (`W_rot = W @ H64^T`).
- `sph3_u4_fp16` (4-bit S63 LUT16): `w` bytes shape `[R, C / 2]` with even index `2k` in low nibble `(& 0x0F)` and odd index `2k+1` in high nibble `(>> 4)`, plus `fp16` block scale `gam` shape `[R, C / 64]`.
- `sph3_i8_fp16` (8-bit symmetric INT8): `w` int8 bytes shape `[R, C]`, plus `fp16` block `amax` scales shape `[R, C / 64]`. At runtime: `w_fp = int8 * (amax / 127.0)`.

## 3. Standalone Embedded Assets
All non-linear tensors and runtime assets are stored directly in `toc`:
- `encoder.conv1.weight` `[1280, 3, 128]` (`raw_fp16`, MLX `(O, K, I)` order; PyTorch transposes to `(O, I, K)` on load)
- `encoder.conv2.weight` `[1280, 3, 1280]` (`raw_fp16`)
- `encoder.positional_embedding` `[1500, 1280]` & `decoder.positional_embedding` `[448, 1280]` (`raw_fp16`)
- All 324 LayerNorm & 416 bias tensors (`raw_fp32`)
- `alignment_heads` `[10, 2]` (`raw_i32`)
- `pi0_tail_importance` `[1500]` (`raw_fp32`)
- `mel_filters_128` `[128, 201]` (`raw_fp32`)
- `multilingual_tiktoken` (`raw_u8`, full 50,257 BPE table + 100 languages + 1,501 timestamp tokens = 51,866 vocab)
