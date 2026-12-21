/*
 * include/sph/sph_simd.h — Pure C11 CPU SIMD Backend Table & ISA Dispatch ABI (Step B)
 * ====================================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Normative invariants enforced by this header (D-01, D-02, D-03, D-05, D-08):
 *   - Pure C11 ABI (clean under -std=c11 and -std=c++17 -Wall -Wextra -Werror -Wpedantic)
 *   - Zero platform SIMD headers (<immintrin.h>, <arm_neon.h>), zero C++, zero wchar_t
 *   - Every public input/info struct begins with `uint32_t struct_size; uint32_t version;`
 *   - Plain C function-pointer table isolating ISA translation units across LTO-off borders
 *   - Zero heap allocations, zero thread_local, and zero mutable static state in hot kernels
 */

#ifndef SPH_SIMD_H
#define SPH_SIMD_H

#include "sph/sph_format.h"
#include "sph/sph_reader.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_SIMD_ABI_VERSION 1U

/* -------------------------------------------------------------------------- */
/* Host CPU Architecture Kind, Feature Bitmasks, and Backend ISA Identifiers  */
/* -------------------------------------------------------------------------- */

typedef enum sph_cpu_arch {
    SPH_CPU_ARCH_UNKNOWN = 0,
    SPH_CPU_ARCH_X86_64  = 1,
    SPH_CPU_ARCH_ARM64   = 2
} sph_cpu_arch_t;

/* Runtime-detected & OS-validated CPU SIMD feature bitmask (`uint64_t`) */
#define SPH_CPU_FEAT_NONE          ((uint64_t)0ULL)
#define SPH_CPU_FEAT_NEON          ((uint64_t)1ULL << 0) /* ARM64 AdvSIMD / NEON */
#define SPH_CPU_FEAT_NEON_DOTPROD  ((uint64_t)1ULL << 1) /* ARMv8.2-A FEAT_DotProd (SDOT/UDOT) */
#define SPH_CPU_FEAT_NEON_I8MM     ((uint64_t)1ULL << 2) /* ARMv8.6-A FEAT_I8MM (SMMLA/UMMLA) */
#define SPH_CPU_FEAT_AVX2          ((uint64_t)1ULL << 3) /* x86_64 AVX2 + OSXSAVE + XCR0 YMM */
#define SPH_CPU_FEAT_FMA           ((uint64_t)1ULL << 4) /* x86_64 FMA3 + OSXSAVE + XCR0 YMM */
#define SPH_CPU_FEAT_F16C          ((uint64_t)1ULL << 5) /* x86_64 F16C + OSXSAVE + XCR0 YMM */
#define SPH_CPU_FEAT_AVX_VNNI      ((uint64_t)1ULL << 6) /* x86_64 AVX-VNNI + OSXSAVE + XCR0 YMM */
#define SPH_CPU_FEAT_AVX512F       ((uint64_t)1ULL << 7) /* x86_64 AVX-512F + OSXSAVE + XCR0 ZMM */

#define SPH_CPU_FEAT_KNOWN_MASK_B  (SPH_CPU_FEAT_NEON | \
                                    SPH_CPU_FEAT_NEON_DOTPROD | \
                                    SPH_CPU_FEAT_NEON_I8MM | \
                                    SPH_CPU_FEAT_AVX2 | \
                                    SPH_CPU_FEAT_FMA | \
                                    SPH_CPU_FEAT_F16C | \
                                    SPH_CPU_FEAT_AVX_VNNI | \
                                    SPH_CPU_FEAT_AVX512F)

#define SPH_CPU_FEAT_ALL           (~(uint64_t)0ULL)

/* Convenience `allowed_isa_mask` presets for `sph_simd_select_backend()` */
#define SPH_ISA_MASK_BASELINE      SPH_CPU_FEAT_NONE
#define SPH_ISA_MASK_NEON          SPH_CPU_FEAT_NEON
#define SPH_ISA_MASK_NEON_DOTPROD  (SPH_CPU_FEAT_NEON | SPH_CPU_FEAT_NEON_DOTPROD)
#define SPH_ISA_MASK_NEON_I8MM     (SPH_ISA_MASK_NEON_DOTPROD | SPH_CPU_FEAT_NEON_I8MM)
#define SPH_ISA_MASK_AVX2          (SPH_CPU_FEAT_AVX2 | SPH_CPU_FEAT_FMA | SPH_CPU_FEAT_F16C)
#define SPH_ISA_MASK_AVX_VNNI      (SPH_ISA_MASK_AVX2 | SPH_CPU_FEAT_AVX_VNNI)
#define SPH_ISA_MASK_AVX512        (SPH_ISA_MASK_AVX2 | SPH_CPU_FEAT_AVX512F)

typedef enum sph_simd_isa_id {
    SPH_SIMD_ISA_BASELINE     = 0,
    SPH_SIMD_ISA_NEON         = 1,
    SPH_SIMD_ISA_NEON_DOTPROD = 2,
    SPH_SIMD_ISA_AVX2         = 3,
    SPH_SIMD_ISA_AVX_VNNI     = 4,
    SPH_SIMD_ISA_AVX512       = 5,
    SPH_SIMD_ISA_NEON_I8MM    = 6
} sph_simd_isa_id_t;

/* -------------------------------------------------------------------------- */
/* Versioned CPU Capabilities Record (`struct_size` + `version` first)        */
/* -------------------------------------------------------------------------- */

typedef struct sph_cpu_caps {
    uint32_t struct_size;       /* Initialize to sizeof(sph_cpu_caps_t) */
    uint32_t version;           /* Initialize to SPH_SIMD_ABI_VERSION (1) */
    uint32_t arch;              /* sph_cpu_arch_t */
    uint32_t os_avx_saved;      /* 1 if x86 OSXSAVE && XCR0[2:1] == 0b11, else 0 */
    uint32_t os_avx512_saved;   /* 1 if x86 OSXSAVE && XCR0[7:5,2:1] == 0xE6, else 0 */
    uint32_t reserved0;         /* Zeroed by callee */
    uint64_t features;          /* OS-validated SPH_CPU_FEAT_* bitmask */
    uint64_t compiled_features; /* Bitmask of SPH_CPU_FEAT_* kernels built into binary */
} sph_cpu_caps_t;

SPH_STATIC_ASSERT(offsetof(sph_cpu_caps_t, struct_size) == 0U,
                  "sph_cpu_caps_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_cpu_caps_t, version) == 4U,
                  "sph_cpu_caps_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_cpu_caps_t) == 40U,
                  "sph_cpu_caps_t must be 40 bytes");

/* -------------------------------------------------------------------------- */
/* Zero-Allocation Self-Contained Tensor Decode / QGEMV / QGEMM Descriptor    */
/* -------------------------------------------------------------------------- */

typedef struct sph_tensor_desc {
    uint32_t    struct_size;               /* Initialize to sizeof(sph_tensor_desc_t) */
    uint32_t    version;                   /* Initialize to SPH_SIMD_ABI_VERSION (1) */
    uint32_t    container_kind;            /* sph_container_kind_t (0 if standalone) */
    uint32_t    tensor_id;                 /* Diagnostic tensor_id (0 if standalone) */
    uint32_t    logical_dtype;             /* sph_dtype_t (FP32 / FP16 / BF16) */
    uint32_t    codec_id;                  /* sph_codec_t */
    uint32_t    rank;                      /* 0 .. SPH_MAX_TENSOR_RANK_V1 (8) */
    uint32_t    legacy_transposed;         /* 1 if stored transposed [C, R] */

    /* Primary payload bytes */
    const void* data;                      /* Primary encoded or raw element bytes */
    uint64_t    data_nbytes;               /* Byte length of primary buffer */
    uint64_t    abs_data_offset;           /* File byte offset for diagnostic reporting */
    uint64_t    element_count;             /* Product of shape[0..rank-1] (1 if rank==0) */
    uint64_t    shape[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    strides[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    block_shape[SPH_MAX_TENSOR_RANK_V1];

    /* Auxiliary stream bytes (VQ_SIGN_IDX packed sign bits or SPH3V30 split off_sc) */
    const void* aux_data;
    uint64_t    aux_nbytes;
    uint64_t    abs_aux_offset;

    /* Codebook descriptor (U4_LUT16, VQ_SIGN_IDX, SPH3_U4_FP16, SPH4_Q4_G64, SPH4_Q3_VQ) */
    const void* codebook_data;             /* Pointer to FP32 or FP16 table entries */
    uint32_t    codebook_dtype;            /* SPH_DTYPE_FP32 or SPH_DTYPE_FP16 */
    uint32_t    codebook_entries;          /* 16 for LUT16, 256 for VQ256 */
    uint32_t    codebook_vector_dim;       /* 1 for LUT16, 4 for VQ256 */
    uint32_t    codebook_id;               /* Diagnostic codebook index */

    /* Primary separate scale tensor descriptor (U4_LUT16, I8_SYM, VQ_SIGN_IDX) */
    const void* scale_data;
    uint64_t    scale_nbytes;
    uint64_t    abs_scale_offset;          /* Exact file byte offset of scale tensor */
    uint32_t    scale_tensor_id;           /* Diagnostic scale_tensor_id (UINT32_MAX if N/A) */
    uint32_t    scale_dtype;               /* FP32, FP16, BF16, or UE8M0 (255 -> INVALID) */
    uint32_t    scale_codec_id;            /* SPH_CODEC_RAW (depth 1) or quantized (depth 2) */
    uint32_t    scale_rank;
    uint64_t    scale_shape[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    scale_strides[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    scale_block_shape[SPH_MAX_TENSOR_RANK_V1];

    /* Optional depth-2 leaf scale fields (used only when scale_codec_id != SPH_CODEC_RAW) */
    const void* scale_aux_data;
    uint64_t    abs_scale_aux_offset;
    const void* scale_codebook_data;
    uint32_t    scale_codebook_dtype;
    uint32_t    scale_codebook_entries;
    uint32_t    scale_codebook_vector_dim;
    uint32_t    leaf_scale_tensor_id;
    const void* leaf_scale_data;
    uint64_t    abs_leaf_scale_offset;
    uint32_t    leaf_scale_dtype;
    uint32_t    leaf_scale_rank;
    uint64_t    leaf_scale_strides[SPH_MAX_TENSOR_RANK_V1];

    /* Orthogonal transform state (`BAKED` must NEVER re-apply; `RUNTIME` applies) */
    uint32_t    transform_id;              /* 0 if none */
    uint32_t    transform_alg;             /* sph_transform_alg_t (NONE / FWHT / RHT_SIGNS) */
    uint32_t    transform_dim;             /* 64 in Step A/B */
    uint32_t    transform_axis;            /* Logical transform axis */
    uint32_t    transform_state;           /* sph_transform_state_t (NONE / BAKED / RUNTIME) */
    uint32_t    rht_sign_dtype;            /* SPH_DTYPE_RAW_I8 (+-1) or SPH_DTYPE_RAW_U8 (bits) */
    uint32_t    rht_sign_tensor_id;        /* Diagnostic sign_tensor_id */
    uint32_t    reserved0;
    const void* rht_sign_data;             /* Explicit sign bytes (never PRNG!) */
    uint64_t    rht_n_signs;               /* 64 or shape[transform_axis] */
    uint64_t    abs_rht_sign_offset;       /* Exact file offset of RHT sign tensor */
} sph_tensor_desc_t;

SPH_STATIC_ASSERT(offsetof(sph_tensor_desc_t, struct_size) == 0U,
                  "sph_tensor_desc_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_tensor_desc_t, version) == 4U,
                  "sph_tensor_desc_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_tensor_desc_t) == 720U,
                  "sph_tensor_desc_t must be 720 bytes on 64-bit targets");
#endif

/* -------------------------------------------------------------------------- */
/* Plain C Function-Pointer Types for Selected CPU SIMD Backend (`D-02/D-03`) */
/* -------------------------------------------------------------------------- */

/*
 * Dequantizes all Step A codecs (`RAW`, `U4_LUT16`, `I8_SYM` + `UE8M0`,
 * `VQ_SIGN_IDX`, `SPH3_U4_FP16`, `SPH3_I8_FP16`, `SPH4_Q4_G64`, `SPH4_Q3_VQ`,
 * `SPH4_Q8_G64`) into canonical row-major `FP32`, applying `RUNTIME` transforms
 * (`FWHT-64`, `RHT_SIGNS-64`) along logical slices while leaving `BAKED` untouched.
 */
typedef sph_status_t (*sph_simd_dequant_f32_fn)(
    const sph_tensor_desc_t* desc,
    float*                   out_f32,
    size_t                   out_elem_capacity,
    sph_error_t*             out_err);

/* 6-stage orthonormal binary32 FWHT-64 butterfly (* 0.125f, 0 ULP vs A2 judge) */
typedef void (*sph_simd_fwht64_f32_fn)(float a[64]);

/* Dense FP32 inner product: *out_dot = sum_{i=0..n-1} a[i] * b[i] */
typedef sph_status_t (*sph_simd_dot_f32_fn)(
    const float* a,
    const float* b,
    size_t       n,
    float*       out_dot);

/*
 * Dense FP32 GEMV (M = 1): y[r] = sum_{c=0..k-1} w[r * ldw + c] * x[c]
 * for r in [0, n), where W is [n, k] row-major (`ldw >= k`).
 */
typedef sph_status_t (*sph_simd_gemv_f32_fn)(
    const float* w,
    size_t       ldw,
    const float* x,
    float*       y,
    size_t       n,
    size_t       k);

/*
 * Dense FP32 GEMM (M >= 1): y[row * ldy + col] = sum_{c=0..k-1} x[row * ldx + c] * w[col * ldw + c]
 * for row in [0, m), col in [0, n), where X is [m, k] (`ldx >= k`), W is [n, k] (`ldw >= k`),
 * and Y is [m, n] (`ldy >= n`).
 */
typedef sph_status_t (*sph_simd_gemm_f32_fn)(
    const float* x,
    size_t       ldx,
    const float* w,
    size_t       ldw,
    float*       y,
    size_t       ldy,
    size_t       m,
    size_t       n,
    size_t       k);

/*
 * Quantized GEMV (M = 1): y[col] = sum_{c=0..k-1} dequant(W)[col, c] * x[c]
 * for col in [0, n), directly from compressed 2D matrix W [n, k] (`U4_LUT16`,
 * `I8_SYM`, `SPH4_Q4_G64`, `SPH4_Q8_G64`, and `RAW` floats) with 0 heap allocations.
 */
typedef sph_status_t (*sph_simd_qgemv_f32_fn)(
    const sph_tensor_desc_t* w_desc,
    const float*             x,
    float*                   y,
    size_t                   n,
    size_t                   k,
    sph_error_t*             out_err);

/*
 * Quantized GEMM (M >= 1): y[row * ldy + col] = sum_{c=0..k-1} x[row * ldx + c] * dequant(W)[col, c]
 * for row in [0, m), col in [0, n), directly from compressed 2D matrix W [n, k] (`U4_LUT16`,
 * `I8_SYM`, `SPH4_Q4_G64`, `SPH4_Q8_G64`, and `RAW` floats) with 0 heap allocations.
 */
typedef sph_status_t (*sph_simd_qgemm_f32_fn)(
    const sph_tensor_desc_t* w_desc,
    const float*             x,
    size_t                   ldx,
    float*                   y,
    size_t                   ldy,
    size_t                   m,
    size_t                   n,
    size_t                   k,
    sph_error_t*             out_err);

/*
 * Deterministic FP32 Top-K selection (`D-05` discrete selection parity contract):
 * For each row r in [0, m), selects top `k` scores from `scores[r * ld_scores + 0..n-1]`
 * sorted descending by value, with exact ties broken by smaller index (`idx_a < idx_b`).
 * Guarantees 100% identical IDs across all ISA backends and between M = 1 and M > 1.
 */
typedef sph_status_t (*sph_simd_topk_f32_fn)(
    const float* scores,
    size_t       ld_scores,
    size_t       m,
    size_t       n,
    size_t       k,
    float*       out_values,
    uint32_t*    out_indices);

/* -------------------------------------------------------------------------- */
/* Flat C Backend Function-Pointer Table (`struct_size` + `version` first)    */
/* -------------------------------------------------------------------------- */

typedef struct sph_simd_backend {
    uint32_t                struct_size;       /* Initialize to sizeof(sph_simd_backend_t) */
    uint32_t                version;           /* Initialize to SPH_SIMD_ABI_VERSION (1) */
    uint32_t                isa_id;            /* sph_simd_isa_id_t */
    uint32_t                reserved0;         /* Zeroed by callee */
    uint64_t                required_features; /* SPH_CPU_FEAT_* required by this table */
    const char*             name;              /* Static ASCII name: "baseline", "neon", ... */
    sph_simd_dequant_f32_fn dequant_f32;
    sph_simd_fwht64_f32_fn  fwht64_f32;
    sph_simd_dot_f32_fn     dot_f32;
    sph_simd_gemv_f32_fn    gemv_f32;
    sph_simd_gemm_f32_fn    gemm_f32;
    sph_simd_qgemv_f32_fn   qgemv_f32;
    sph_simd_qgemm_f32_fn   qgemm_f32;
    sph_simd_topk_f32_fn    topk_f32;
} sph_simd_backend_t;

SPH_STATIC_ASSERT(offsetof(sph_simd_backend_t, struct_size) == 0U,
                  "sph_simd_backend_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_simd_backend_t, version) == 4U,
                  "sph_simd_backend_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_simd_backend_t) == 96U,
                  "sph_simd_backend_t must be 96 bytes on 64-bit targets");
#endif

/* -------------------------------------------------------------------------- */
/* Struct Initializers, Runtime ISA Dispatch, and Reader Descriptor Bridge    */
/* -------------------------------------------------------------------------- */

void sph_cpu_caps_init(sph_cpu_caps_t* caps);
void sph_tensor_desc_init(sph_tensor_desc_t* desc);
void sph_simd_backend_init(sph_simd_backend_t* backend);

/* Detects runtime CPU & OS SIMD capabilities without -march=native assumptions. */
sph_status_t sph_simd_detect_caps(
    sph_cpu_caps_t* out_caps,
    sph_error_t*    out_err);

/*
 * Selects the highest-priority compiled & OS-validated CPU backend whose
 * `required_features` are permitted by `(detected_features & allowed_isa_mask)`.
 * Passing `SPH_ISA_MASK_BASELINE` (0) forces `"baseline"`; `SPH_ISA_MASK_NEON`
 * forces `"neon"` (masking out DotProd); `SPH_CPU_FEAT_ALL` (~0ULL) picks the best ISA.
 */
sph_status_t sph_simd_select_backend(
    uint64_t            allowed_isa_mask,
    sph_simd_backend_t* out_backend,
    sph_error_t*        out_err);

/*
 * Explicitly queries a specific `sph_simd_isa_id_t` table. Returns
 * `SPH_ERR_UNSUPPORTED_FEATURE` (never exposing unsafe pointers) if the requested
 * ISA is either not compiled into this binary or not supported by the host CPU/OS.
 */
sph_status_t sph_simd_get_backend_by_isa(
    uint32_t            isa_id,
    sph_simd_backend_t* out_backend,
    sph_error_t*        out_err);

/*
 * Populates a zero-allocation `sph_tensor_desc_t` pointing directly into an opened
 * `sph_reader_t` (`SPH Unified`, `SPH3V30`, or `SPH4CPU`). Caller must keep `reader`
 * open while using `out_desc`.
 */
sph_status_t sph_simd_desc_from_reader(
    const sph_reader_t* reader,
    uint32_t            tensor_id,
    uint32_t            apply_runtime_transform,
    sph_tensor_desc_t*  out_desc,
    sph_error_t*        out_err);

/* Convenience wrapper executing `backend->dequant_f32` on `reader`'s `tensor_id`. */
sph_status_t sph_simd_decode_reader_tensor_f32(
    const sph_simd_backend_t* backend,
    const sph_reader_t*       reader,
    uint32_t                  tensor_id,
    float*                    out_f32,
    size_t                    out_elem_capacity,
    sph_error_t*              out_err);

/* ========================================================================== */
/* Phase P1 (`v1.1a`) Backward-Compatible Extensions (`D-01 Option A+`/`D-16`)*/
/*   - Frozen `v1.0.1` ABI structs above (`40 B`, `720 B`, `96 B`) untouched. */
/*   - Canonical 136-byte `layout_ver = 1` (`tile_n = 4, K = 64`) repack.     */
/*   - Separate `fast_q8_act` (`D-16`) opcode + isolated `NEON_I8MM` (`M>=2`).*/
/* ========================================================================== */

#define SPH_SIMD_V11_ABI_VERSION          1U
#define SPH_REPACK_LAYOUT_VER_V1          1U
#define SPH_REPACK_TILE_N4                4U
#define SPH_REPACK_K64                    64U
#define SPH_REPACK_EFF_FP16_BLOCK_BYTES   136U

/*
 * Canonical zero-padding 128-byte nibble K-block (`136 B` effective split-stream
 * with separate dense `scales_fp16` stream, `0` padding bytes, `Option A+`):
 *   - `nibbles[4][32]`: 128 B (exact 2 cache lines), packed `even=low / odd=high`
 *     exactly as stored on disk (NEVER expanded to int8 in RAM; serves M=1..N).
 *   - Paired with dense `scales_fp16` (`4 * uint16_t = 8 B` per block -> `136 B`
 *     effective per 4x64 tile, eliminating 24 B/block of zero padding).
 * Note: `blocks` and `scales_fp16` base pointers are 64-byte aligned (`SPH_BASE_ALIGNMENT`).
 */
typedef struct sph_q4_kblock_n4 {
    uint8_t nibbles[4][32];
} sph_q4_kblock_n4_t;

SPH_STATIC_ASSERT(offsetof(sph_q4_kblock_n4_t, nibbles) == 0U,
                  "sph_q4_kblock_n4_t.nibbles must be at offset 0");
SPH_STATIC_ASSERT(sizeof(sph_q4_kblock_n4_t) == 128U,
                  "sph_q4_kblock_n4_t must be 128 bytes");

/* Group-64 symmetric int8 activation block modes (`D-16`) */
#define SPH_ACT_Q8_MODE_ZERO         0U
#define SPH_ACT_Q8_MODE_VALID        1U
#define SPH_ACT_Q8_MODE_F32_FALLBACK 2U

/*
 * Pre-quantized post-transform group-64 activation slice (`D-16`):
 *   - `even[32]` : symmetric int8 `[-127, 127]` for even lanes `0, 2, ..., 62`.
 *   - `odd[32]`  : symmetric int8 `[-127, 127]` for odd lanes `1, 3, ..., 63`.
 *   - `scale`    : `amax / 127.0f` (`0.0f` when `mode == SPH_ACT_Q8_MODE_ZERO`).
 *   - `sum_x`    : exact `sum_{i=0..63} q[i]` for x86 `VPDPBUSD` `-128 * sum_x`.
 *   - `mode`     : `SPH_ACT_Q8_MODE_*` (`F32_FALLBACK` on NaN/Inf/subnormal amax).
 */
typedef struct sph_act_q8_block64 {
    int8_t   even[32];
    int8_t   odd[32];
    float    scale;
    int32_t  sum_x;
    uint32_t mode;
    uint32_t reserved0;
} sph_act_q8_block64_t;

SPH_STATIC_ASSERT(offsetof(sph_act_q8_block64_t, even) == 0U,
                  "sph_act_q8_block64_t.even must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_act_q8_block64_t, odd) == 32U,
                  "sph_act_q8_block64_t.odd must be at offset 32");
SPH_STATIC_ASSERT(offsetof(sph_act_q8_block64_t, scale) == 64U,
                  "sph_act_q8_block64_t.scale must be at offset 64");
SPH_STATIC_ASSERT(offsetof(sph_act_q8_block64_t, sum_x) == 68U,
                  "sph_act_q8_block64_t.sum_x must be at offset 68");
SPH_STATIC_ASSERT(sizeof(sph_act_q8_block64_t) == 80U,
                  "sph_act_q8_block64_t must be 80 bytes");

/*
 * Versioned read-only descriptor over a 136B split-stream repacked `<= 4`-bit 2D matrix `[rows, cols]`.
 * Supports O(1) row-tile slicing along `n_tiles_n` without copying or allocating.
 */
typedef struct sph_q4_repack_desc {
    uint32_t                  struct_size;      /* Initialize to sizeof(sph_q4_repack_desc_t) */
    uint32_t                  version;          /* Initialize to SPH_SIMD_V11_ABI_VERSION (1) */
    uint32_t                  layout_ver;       /* SPH_REPACK_LAYOUT_VER_V1 (1) */
    uint32_t                  tile_n;           /* SPH_REPACK_TILE_N4 (4) */
    uint64_t                  rows;             /* Logical output rows N */
    uint64_t                  cols;             /* Logical reduction cols K (K % 64 == 0) */
    uint64_t                  n_tiles_n;        /* (rows + 3) / 4 */
    uint64_t                  blocks_per_row;   /* cols / 64 */
    uint32_t                  source_codec_id;  /* Original sph_codec_t */
    uint32_t                  scale_is_fp16;    /* 1 if scales_fp16 authoritative, 0 if scales_f32 */
    uint32_t                  can_fast_q8;      /* 1 if lut_i8 valid, 0 -> strict FP32 LUT fallback */
    float                     lut_scale;        /* lut_amax / 127.0f */
    int8_t                    lut_i8[16];       /* Quantized LUT entries in [-127, 127] */
    float                     lut_f32[16];      /* Exact FP32 LUT entries */
    const sph_q4_kblock_n4_t* blocks;           /* [n_tiles_n * blocks_per_row] 128B nibble blocks */
    const uint16_t*           scales_fp16;      /* [n_tiles_n * blocks_per_row * 4] 8B/blk if scale_is_fp16 */
    const float*              scales_f32;       /* [n_tiles_n * blocks_per_row * 4] if !scale_is_fp16 */
    uint32_t                  transform_alg;    /* sph_transform_alg_t */
    uint32_t                  transform_state;  /* sph_transform_state_t */
    uint32_t                  transform_axis;   /* 1 when RUNTIME transform applies on K */
    uint32_t                  rht_sign_dtype;   /* SPH_DTYPE_RAW_I8 or SPH_DTYPE_RAW_U8 */
    const void*               rht_sign_data;    /* Explicit sign bytes (nullable) */
    uint64_t                  rht_n_signs;      /* 64 or cols */
} sph_q4_repack_desc_t;

static inline uint64_t sph_q4_repack_total_bytes_checked(const sph_q4_repack_desc_t* d_ptr) {
    if (d_ptr == NULL) {
        return 0ULL;
    }
    const uint64_t nt = (uint64_t)d_ptr->n_tiles_n;
    const uint64_t bpr = (uint64_t)d_ptr->blocks_per_row;
    const uint64_t row_b =
        (uint64_t)sizeof(sph_q4_kblock_n4_t) + ((d_ptr->scale_is_fp16 != 0U) ? 8ULL : 16ULL);
    if (nt == 0ULL || bpr == 0ULL) {
        return 0ULL;
    }
    if (nt > (UINT64_MAX / bpr)) {
        return 0ULL;
    }
    const uint64_t prod = nt * bpr;
    if (prod > (UINT64_MAX / row_b)) {
        return 0ULL;
    }
    return prod * row_b;
}

#define SPH_Q4_REPACK_TOTAL_BYTES(d_ptr) sph_q4_repack_total_bytes_checked((d_ptr))

SPH_STATIC_ASSERT(offsetof(sph_q4_repack_desc_t, struct_size) == 0U,
                  "sph_q4_repack_desc_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_q4_repack_desc_t, version) == 4U,
                  "sph_q4_repack_desc_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_q4_repack_desc_t, lut_i8) == 64U,
                  "sph_q4_repack_desc_t.lut_i8 must be at offset 64");
SPH_STATIC_ASSERT(offsetof(sph_q4_repack_desc_t, lut_f32) == 80U,
                  "sph_q4_repack_desc_t.lut_f32 must be at offset 80");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_q4_repack_desc_t) == 200U,
                  "sph_q4_repack_desc_t must be 200 bytes on 64-bit targets");
#endif

/*
 * External `.sphcache` lookup key (`D-01 Option A+`):
 * Tuple `(content_digest, codec_ver, transform_ver, backend_id, isa_id, layout_ver=1, tile_n=4)`.
 * Activation mode (`fast_q8_act` vs `strict_f32`) is NEVER part of the cache key!
 */
typedef struct sph_repack_cache_key {
    uint32_t struct_size;        /* Initialize to sizeof(sph_repack_cache_key_t) */
    uint32_t version;            /* Initialize to SPH_SIMD_V11_ABI_VERSION (1) */
    uint8_t  content_digest[32]; /* BLAKE3-256 over tensor payload + scale + LUT + RHT signs */
    uint32_t codec_ver;          /* Source codec identifier & version */
    uint32_t transform_ver;      /* Packed transform alg/state/axis/dim */
    uint32_t backend_id;         /* Backend family (1 = CPU_SIMD) */
    uint32_t isa_id;             /* Layout ISA class (0 = hardware-neutral CPU 136B) */
    uint32_t layout_ver;         /* SPH_REPACK_LAYOUT_VER_V1 (1) */
    uint32_t tile_n;             /* SPH_REPACK_TILE_N4 (4) */
} sph_repack_cache_key_t;

SPH_STATIC_ASSERT(offsetof(sph_repack_cache_key_t, struct_size) == 0U,
                  "sph_repack_cache_key_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_repack_cache_key_t, version) == 4U,
                  "sph_repack_cache_key_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_repack_cache_key_t) == 64U,
                  "sph_repack_cache_key_t must be 64 bytes");

/* Opaque owning handle for a 64B-aligned 136B split-stream repacked tensor */
typedef struct sph_repack_tensor sph_repack_tensor_t;

void sph_q4_repack_desc_init(sph_q4_repack_desc_t* desc);
void sph_repack_cache_key_init(sph_repack_cache_key_t* key);

/* Returns 1 if `desc` is eligible for 136B `layout_ver = 1` Q4 repack, else 0. */
uint32_t sph_repack_q4_is_eligible(const sph_tensor_desc_t* desc);

/* Computes deterministic `.sphcache` key from `desc` (`activation_mode` excluded). */
sph_status_t sph_repack_q4_make_cache_key(
    const sph_tensor_desc_t* desc,
    uint32_t                 backend_id,
    uint32_t                 isa_id,
    sph_repack_cache_key_t*  out_key,
    sph_error_t*             out_err);

/*
 * Repacks an eligible `<= 4`-bit 2D tensor into 64B-aligned 136B split-stream blocks (`Option A+`),
 * validating all weight scales and LUT finiteness upfront (`SPH_ERR_INVALID_SCALE`).
 * If `cache_dir_utf8` is non-NULL and non-empty:
 *   - Attempts atomic verified load from `<cache_dir>/<key_hex>.sphcache` (magic, key,
 *     exact byte size, and BLAKE3-256 verified; any corruption silently falls back to RAM
 *     recompute without failing open).
 *   - On miss/invalid cache, writes `<cache_dir>/<key_hex>.sphcache.tmp.<pid>.<seq>`
 *     and atomically renames into place.
 *   - Optional `*out_cache_hit` is set to `1` on verified cache hit, `0` on RAM compute.
 */
sph_status_t sph_repack_q4_create(
    const sph_tensor_desc_t*       desc,
    const sph_repack_cache_key_t*  cache_key_nullable,
    const char*                    cache_dir_utf8_nullable,
    sph_repack_tensor_t**          out_repack,
    uint32_t*                      out_cache_hit_nullable,
    sph_error_t*                   out_err);

void sph_repack_q4_destroy(sph_repack_tensor_t* repack);

sph_status_t sph_repack_q4_get_desc(
    const sph_repack_tensor_t* repack,
    sph_q4_repack_desc_t*      out_desc);

/* O(1) zero-allocation 4-row tile slice `[row_start, row_end)` (`row_start % 4 == 0`). */
sph_status_t sph_repack_q4_slice_rows(
    const sph_q4_repack_desc_t* src,
    uint64_t                    row_start,
    uint64_t                    row_end,
    sph_q4_repack_desc_t*       out_slice);

/* -------------------------------------------------------------------------- */
/* Separate `v1.1` Fast Quantized-Activation (`D-16`) & Repack Kernel VTable  */
/* -------------------------------------------------------------------------- */

/* Copies M rows of [K] activations into `out_x_post` [M, K], applying RUNTIME RHT+FWHT-64 */
typedef sph_status_t (*sph_simd_prepare_act_f32_fn)(
    const sph_q4_repack_desc_t* repack_desc_nullable,
    const float*                x_in,
    size_t                      ldx,
    size_t                      m,
    size_t                      k,
    float*                      out_x_post);

/* Post-RUNTIME-transform group-64 symmetric int8 activation quantizer (`D-16`) */
typedef sph_status_t (*sph_simd_quantize_act_q8_g64_fn)(
    const sph_q4_repack_desc_t* repack_desc_nullable,
    const float*                x_in,
    size_t                      ldx,
    size_t                      m,
    size_t                      k,
    sph_act_q8_block64_t*       out_q8,
    float*                      out_x_post_f32_nullable,
    uint8_t*                    out_row_fallback);

/*
 * Separate `fast_q8_act` M=1 GEMV opcode (`D-16`):
 *   y[col] = sum_b float32(dot_i32(lut_i8[idx_b], x_i8_b)) * ((lut_scale * w_scale_b) * x_scale_b)
 * Always routes to `SDOT` (never `SMMLA`) on ARM64 when `M == 1`.
 */
typedef sph_status_t (*sph_simd_q4_repack_fast_q8_gemv_fn)(
    const sph_q4_repack_desc_t* w_repack,
    const sph_act_q8_block64_t* x_q8,
    const float*                x_post_f32_nullable,
    uint32_t                    x_has_fallback,
    float*                      y,
    size_t                      n,
    size_t                      k);

/*
 * Separate `fast_q8_act` M>=1 GEMM opcode (`D-16`):
 *   Guarantees 0-ULP batch-invariant reduction (`M = 1` == `M > 1`).
 *   Routes `M >= 2` to `SPH_SIMD_ISA_NEON_I8MM` (`SMMLA`) when supported & allowed,
 *   and `M == 1` strictly to `SDOT`.
 */
typedef sph_status_t (*sph_simd_q4_repack_fast_q8_gemm_fn)(
    const sph_q4_repack_desc_t* w_repack,
    const sph_act_q8_block64_t* x_q8,
    const float*                x_post_f32_nullable,
    const uint8_t*              row_has_fallback_nullable,
    float*                      y,
    size_t                      ldy,
    size_t                      m,
    size_t                      n,
    size_t                      k);

/*
 * Strict `FP32 LUT` GEMV/GEMM (`M >= 1`) over the same 136B split-stream repacked buffer
 * (`x_post_f32` already post-RUNTIME-transform with stride `ldx >= k`).
 * Used for `Cohere` Conformer, strict `lm_head`, and `--strict-f32-act`.
 */
typedef sph_status_t (*sph_simd_q4_repack_strict_f32_gemm_fn)(
    const sph_q4_repack_desc_t* w_repack,
    const float*                x_post_f32,
    size_t                      ldx,
    float*                      y,
    size_t                      ldy,
    size_t                      m,
    size_t                      n,
    size_t                      k);

/*
 * Pure FP32 SIMD GatedDeltaNet single value-head recurrent step (`D-05`, 0 double loops):
 *   Updates column-major `sh[dn_hd * dn_hd]` in-place and writes unnormalized `out_head[dn_hd]`.
 */
typedef void (*sph_simd_deltanet_head_step_f32_fn)(
    float*       sh,
    const float* qm,
    const float* km,
    const float* vm,
    float        g_dec,
    float        beta,
    size_t       dn_hd,
    float*       out_head);

typedef struct sph_simd_fast_backend_v11 {
    uint32_t                                struct_size;
    uint32_t                                version;
    uint32_t                                m1_isa_id;         /* ISA for M=1 (never NEON_I8MM) */
    uint32_t                                gemm_isa_id;       /* ISA for M>=2 (NEON_I8MM if active) */
    uint64_t                                active_features;
    const char*                             m1_name;
    const char*                             gemm_name;
    sph_simd_prepare_act_f32_fn             prepare_act_f32;
    sph_simd_quantize_act_q8_g64_fn         quantize_act_q8;
    sph_simd_q4_repack_fast_q8_gemv_fn      fast_q8_gemv_f32;
    sph_simd_q4_repack_fast_q8_gemm_fn      fast_q8_gemm_f32;
    sph_simd_q4_repack_strict_f32_gemm_fn   strict_f32_gemm;
    sph_simd_deltanet_head_step_f32_fn      deltanet_step_f32;
} sph_simd_fast_backend_v11_t;

SPH_STATIC_ASSERT(offsetof(sph_simd_fast_backend_v11_t, struct_size) == 0U,
                  "sph_simd_fast_backend_v11_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_simd_fast_backend_v11_t, version) == 4U,
                  "sph_simd_fast_backend_v11_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_simd_fast_backend_v11_t) == 88U,
                  "sph_simd_fast_backend_v11_t must be 88 bytes on 64-bit targets");
#endif

void sph_simd_fast_backend_v11_init(sph_simd_fast_backend_v11_t* out_fast);

sph_status_t sph_simd_select_fast_backend_v11(
    uint64_t                     allowed_isa_mask,
    sph_simd_fast_backend_v11_t* out_fast,
    sph_error_t*                 out_err);

sph_status_t sph_simd_get_fast_backend_by_isa_v11(
    uint32_t                     isa_id,
    sph_simd_fast_backend_v11_t* out_fast,
    sph_error_t*                 out_err);

/* -------------------------------------------------------------------------- */
/* Pure C11 `v1.1` Runtime Configuration & Telemetry Hooks (`libsph_runtime`) */
/* (`include/sph/sph_runtime.h` remains 100% frozen at `v1.0.1`)              */
/* -------------------------------------------------------------------------- */

struct sph_runtime_model;
struct sph_runtime_session;
struct sph_runtime_open_opts;
struct sph_session_config;

typedef enum sph_act_mode_v11 {
    SPH_ACT_MODE_AUTO_D16   = 0, /* Architecture-promoted default (D-16) */
    SPH_ACT_MODE_STRICT_F32 = 1, /* Strict v1.0.1 FP32 activations */
    SPH_ACT_MODE_FAST_Q8    = 2  /* Group-64 symmetric int8 activations (D-16) */
} sph_act_mode_v11_t;

typedef struct sph_runtime_perf_telemetry_v11 {
    uint32_t struct_size;
    uint32_t version;
    uint32_t activation_mode;     /* Effective SPH_ACT_MODE_STRICT_F32 or FAST_Q8 */
    uint32_t lm_head_mode;        /* Effective SPH_ACT_MODE_STRICT_F32 or FAST_Q8 */
    uint32_t num_threads;         /* Effective worker thread count (>= 1) */
    uint32_t repack_layout_ver;   /* Active repack layout version (1=Q4 136B, 2=Q5, 3=Q6), else 0 */
    uint32_t repack_tensors;      /* Number of split-stream repacked matrices */
    uint32_t repack_cache_hits;   /* Verified .sphcache hits during open */
    uint32_t repack_cache_writes; /* Atomic .sphcache writes during open */
    uint32_t detected_p_cores;    /* Host P-core count resolved when num_threads == 0 */
} sph_runtime_perf_telemetry_v11_t;

SPH_STATIC_ASSERT(offsetof(sph_runtime_perf_telemetry_v11_t, struct_size) == 0U,
                  "sph_runtime_perf_telemetry_v11_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_runtime_perf_telemetry_v11_t, version) == 4U,
                  "sph_runtime_perf_telemetry_v11_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_runtime_perf_telemetry_v11_t) == 40U,
                  "sph_runtime_perf_telemetry_v11_t must be 40 bytes");

void sph_runtime_perf_telemetry_v11_init(sph_runtime_perf_telemetry_v11_t* out_tel);

/* Resolves host Performance-core (P-core) count (`[1, 64]`) used when `num_threads == 0`. */
uint32_t sph_runtime_detect_p_cores_v11(void);

/* Opens a `.sph` model with an optional `.sphcache` directory for 136B/168B/200B weight repacking. */
sph_status_t sph_runtime_model_open_v11(
    const char*                         path_utf8,
    const struct sph_runtime_open_opts* opts_nullable,
    const char*                         repack_cache_dir_utf8_nullable,
    struct sph_runtime_model**          out_model,
    sph_error_t*                        out_err);

/* Creates a runtime session with explicit `D-16` body and `lm_head` activation modes. */
sph_status_t sph_runtime_session_create_v11(
    const struct sph_runtime_model*  model,
    const struct sph_session_config* config_nullable,
    uint32_t                         activation_mode,
    uint32_t                         lm_head_mode,
    struct sph_runtime_session**     out_session,
    sph_error_t*                     out_err);

/* Queries `v1.1` activation, `lm_head`, thread-pool, and split-stream repack telemetry. */
sph_status_t sph_runtime_get_perf_telemetry_v11(
    const struct sph_runtime_session* session,
    sph_runtime_perf_telemetry_v11_t* out_tel);

/* ========================================================================== */
/* Stage D-18 (`v1.1b-SPH4F64`) Extensions:                                   */
/*   - Oracles 5 & 6 (`q5_s_g64` = 21, `q6_s_g64` = 22) scalar block judges.  */
/*   - 3-stream CPU repack (`layout_ver = 2` Q5 168B, `layout_ver = 3` Q6     */
/*     200B) reusing `sph_act_q8_block64_t` with 0 edits to frozen structs.   */
/*   - Versioned C11 sliding penalty window `penalty_last_n` (`D-15`/`D-18`). */
/* ========================================================================== */

#define SPH_SIMD_V11B_ABI_VERSION          1U
#define SPH_REPACK_LAYOUT_VER_Q5_V2        2U
#define SPH_REPACK_LAYOUT_VER_Q6_V3        3U
#define SPH_Q5_WIRE_BLOCK_BYTES            42U
#define SPH_Q6_WIRE_BLOCK_BYTES            50U
#define SPH_Q5_ZERO_POINT                  15
#define SPH_Q6_ZERO_POINT                  31
#define SPH_REPACK_EFF_Q5_BLOCK_BYTES      168U
#define SPH_REPACK_EFF_Q6_BLOCK_BYTES      200U

#define SPH_PENALTY_WINDOW_MAX_V11         4096U
#define SPH_PENALTY_WINDOW_DEFAULT_SPH4F64 64U
#define SPH_PENALTY_WINDOW_UNBOUNDED_D15   UINT32_MAX

/*
 * Standalone Scalar Block Judges — Oracles 5 & 6 (`D-18`):
 *   - `q5_s_g64` (`42 B / 64`): `lo[32]`, `hi1[8]`, binary16 LE `scale` @ `[40..41]`;
 *     `w = (float)((int32_t)q - 15) * scale` (`q = 31 -> +16 * scale`).
 *   - `q6_s_g64` (`50 B / 64`): `lo[32]`, `hi2[16]`, binary16 LE `scale` @ `[48..49]`;
 *     `w = (float)((int32_t)q - 31) * scale` (`q = 63 -> +32 * scale`).
 *   - Rejects binary16 `(bits & 0x7C00) == 0x7C00` (`NaN`/`+-Inf`) with
 *     `SPH_ERR_INVALID_SCALE` at `scale_file_byte_offset`; finite negative and
 *     binary16 subnormal scales are valid.
 */
sph_status_t sph_scalar_decode_sph4_q5_g64_block(
    const uint8_t block42[42],
    uint64_t      scale_file_byte_offset,
    float         out64[64],
    sph_error_t*  out_err);

sph_status_t sph_scalar_decode_sph4_q6_g64_block(
    const uint8_t block50[50],
    uint64_t      scale_file_byte_offset,
    float         out64[64],
    sph_error_t*  out_err);

/*
 * Permuted high-bit streams for 3-stream CPU repack (`tile_n = 4, K = 64`):
 * Permuted once during scalar repack into `even[32]` (`2*j`) and `odd[32]` (`2*j + 1`)
 * lanes so `sph_act_q8_block64_t` is shared 100% unchanged across `Q4` / `Q5` / `Q6`.
 */
typedef struct sph_q5_hi_row64 {
    uint8_t hi_even[4]; /* bit (j & 7) of hi_even[j >> 3] = bit 4 of weight 2*j */
    uint8_t hi_odd[4];  /* bit (j & 7) of hi_odd[j >> 3]  = bit 4 of weight 2*j + 1 */
} sph_q5_hi_row64_t;

SPH_STATIC_ASSERT(sizeof(sph_q5_hi_row64_t) == 8U,
                  "sph_q5_hi_row64_t must be 8 bytes");

typedef struct sph_q5_hi_kblock_n4 {
    sph_q5_hi_row64_t rows[4];
} sph_q5_hi_kblock_n4_t;

SPH_STATIC_ASSERT(sizeof(sph_q5_hi_kblock_n4_t) == 32U,
                  "sph_q5_hi_kblock_n4_t must be 32 bytes");

typedef struct sph_q6_hi_row64 {
    uint8_t hi_even[8]; /* (hi_even[j >> 2] >> (2 * (j & 3))) & 3 = bits 4..5 of weight 2*j */
    uint8_t hi_odd[8];  /* (hi_odd[j >> 2]  >> (2 * (j & 3))) & 3 = bits 4..5 of weight 2*j + 1 */
} sph_q6_hi_row64_t;

SPH_STATIC_ASSERT(sizeof(sph_q6_hi_row64_t) == 16U,
                  "sph_q6_hi_row64_t must be 16 bytes");

typedef struct sph_q6_hi_kblock_n4 {
    sph_q6_hi_row64_t rows[4];
} sph_q6_hi_kblock_n4_t;

SPH_STATIC_ASSERT(sizeof(sph_q6_hi_kblock_n4_t) == 64U,
                  "sph_q6_hi_kblock_n4_t must be 64 bytes");

/*
 * Versioned 3-stream CPU repack descriptor for `Q5` (`layout_ver = 2`, `168 B` effective)
 * and `Q6` (`layout_ver = 3`, `200 B` effective) (`D-18`, `sph_q4_repack_desc_t` untouched).
 * `lo_blocks` is 128B-aligned; `hi_blocks` and `scales_fp16` are 128B-aligned (>= 64B / 8B).
 */
typedef struct sph_qx_repack_desc_v11b {
    uint32_t                  struct_size;     /* Initialize to sizeof(sph_qx_repack_desc_v11b_t) */
    uint32_t                  version;         /* Initialize to SPH_SIMD_V11B_ABI_VERSION (1) */
    uint32_t                  layout_ver;      /* 2 (Q5) or 3 (Q6) */
    uint32_t                  tile_n;          /* SPH_REPACK_TILE_N4 (4) */
    uint64_t                  rows;            /* Logical output rows N */
    uint64_t                  cols;            /* Logical reduction cols K (K % 64 == 0) */
    uint64_t                  n_tiles_n;       /* (rows + 3) / 4 */
    uint64_t                  blocks_per_row;  /* cols / 64 */
    uint32_t                  source_codec_id; /* SPH_CODEC_LEGACY_SPH4_Q5_G64 (21) or Q6 (22) */
    int32_t                   zero_point;      /* 15 (Q5) or 31 (Q6) */
    uint32_t                  hi_block_bytes;  /* 32 (Q5) or 64 (Q6) */
    uint32_t                  can_fast_q8;     /* 1 for centered integer Q5/Q6 */
    const sph_q4_kblock_n4_t* lo_blocks;       /* [n_tiles_n * blocks_per_row] 128B-aligned */
    const void*               hi_blocks;       /* [n_tiles_n * blocks_per_row] 32B (Q5) or 64B (Q6) */
    const uint16_t*           scales_fp16;     /* [n_tiles_n * blocks_per_row * 4] 8B/blk */
    uint32_t                  transform_alg;   /* sph_transform_alg_t */
    uint32_t                  transform_state; /* sph_transform_state_t */
    uint32_t                  transform_axis;  /* 1 when RUNTIME transform applies on K */
    uint32_t                  rht_sign_dtype;  /* SPH_DTYPE_RAW_I8 or SPH_DTYPE_RAW_U8 */
    const void*               rht_sign_data;   /* Explicit sign bytes (nullable) */
    uint64_t                  rht_n_signs;     /* 64 or cols */
} sph_qx_repack_desc_v11b_t;

static inline uint64_t sph_qx_repack_total_bytes_checked(const sph_qx_repack_desc_v11b_t* d_ptr) {
    if (d_ptr == NULL) {
        return 0ULL;
    }
    const uint64_t nt = (uint64_t)d_ptr->n_tiles_n;
    const uint64_t bpr = (uint64_t)d_ptr->blocks_per_row;
    const uint64_t hi_b = (uint64_t)d_ptr->hi_block_bytes;
    if (hi_b > (UINT64_MAX - ((uint64_t)sizeof(sph_q4_kblock_n4_t) + 8ULL))) {
        return 0ULL;
    }
    const uint64_t row_b = (uint64_t)sizeof(sph_q4_kblock_n4_t) + hi_b + 8ULL;
    if (nt == 0ULL || bpr == 0ULL) {
        return 0ULL;
    }
    if (nt > (UINT64_MAX / bpr)) {
        return 0ULL;
    }
    const uint64_t prod = nt * bpr;
    if (prod > (UINT64_MAX / row_b)) {
        return 0ULL;
    }
    return prod * row_b;
}

#define SPH_QX_REPACK_TOTAL_BYTES(d_ptr) sph_qx_repack_total_bytes_checked((d_ptr))

SPH_STATIC_ASSERT(offsetof(sph_qx_repack_desc_v11b_t, struct_size) == 0U,
                  "sph_qx_repack_desc_v11b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_qx_repack_desc_v11b_t, version) == 4U,
                  "sph_qx_repack_desc_v11b_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_qx_repack_desc_v11b_t) == 120U,
                  "sph_qx_repack_desc_v11b_t must be 120 bytes on 64-bit targets");
#endif

typedef struct sph_qx_repack_tensor sph_qx_repack_tensor_t;

void sph_qx_repack_desc_v11b_init(sph_qx_repack_desc_v11b_t* desc);

/* Returns 1 if `desc` is a valid 2D `q5_s_g64` or `q6_s_g64` tensor (`cols % 64 == 0`), else 0. */
uint32_t sph_repack_qx_is_eligible_v11b(const sph_tensor_desc_t* desc);

/* Computes `.sphcache` key including `layout_ver` (`2` or `3`) and `codec_ver` (`21` or `22`). */
sph_status_t sph_repack_qx_make_cache_key_v11b(
    const sph_tensor_desc_t* desc,
    uint32_t                 backend_id,
    uint32_t                 isa_id,
    sph_repack_cache_key_t*  out_key,
    sph_error_t*             out_err);

sph_status_t sph_repack_qx_create_v11b(
    const sph_tensor_desc_t*      desc,
    const sph_repack_cache_key_t* cache_key_nullable,
    const char*                   cache_dir_utf8_nullable,
    sph_qx_repack_tensor_t**      out_repack,
    uint32_t*                     out_cache_hit_nullable,
    sph_error_t*                  out_err);

void sph_repack_qx_destroy_v11b(sph_qx_repack_tensor_t* repack);

sph_status_t sph_repack_qx_get_desc_v11b(
    const sph_qx_repack_tensor_t* repack,
    sph_qx_repack_desc_v11b_t*    out_desc);

/* O(1) zero-allocation 4-row tile slice `[row_start, row_end)` (`row_start % 4 == 0`). */
sph_status_t sph_repack_qx_slice_rows_v11b(
    const sph_qx_repack_desc_v11b_t* src,
    uint64_t                         row_start,
    uint64_t                         row_end,
    sph_qx_repack_desc_v11b_t*       out_slice);

/* Populates transform fields in `out_act_desc` so `fast.prepare_act_f32`/`quantize_act_q8` work directly. */
void sph_qx_repack_fill_act_transform_desc_v11b(
    const sph_qx_repack_desc_v11b_t* src,
    sph_q4_repack_desc_t*            out_act_desc);

/* Separate `D-18` `fast_q8_act` M=1 GEMV opcode for Q5/Q6 (`0 ULP` vs scalar integer ref). */
typedef sph_status_t (*sph_simd_qx_repack_fast_q8_gemv_fn)(
    const sph_qx_repack_desc_v11b_t* w_repack,
    const sph_act_q8_block64_t*      x_q8,
    const float*                     x_post_f32_nullable,
    uint32_t                         x_has_fallback,
    float*                           y,
    size_t                           n,
    size_t                           k);

/* Separate `D-18` `fast_q8_act` M>=1 GEMM opcode for Q5/Q6 (`0 ULP` `M=1 == M>1`). */
typedef sph_status_t (*sph_simd_qx_repack_fast_q8_gemm_fn)(
    const sph_qx_repack_desc_v11b_t* w_repack,
    const sph_act_q8_block64_t*      x_q8,
    const float*                     x_post_f32_nullable,
    const uint8_t*                   row_has_fallback_nullable,
    float*                           y,
    size_t                           ldy,
    size_t                           m,
    size_t                           n,
    size_t                           k);

/* Strict `FP32` GEMV/GEMM (`M >= 1`) over Q5/Q6 split-stream repack (`rel_l2 <= 5e-6`). */
typedef sph_status_t (*sph_simd_qx_repack_strict_f32_gemm_fn)(
    const sph_qx_repack_desc_v11b_t* w_repack,
    const float*                     x_post_f32,
    size_t                           ldx,
    float*                           y,
    size_t                           ldy,
    size_t                           m,
    size_t                           n,
    size_t                           k);

typedef struct sph_simd_qx_backend_v11b {
    uint32_t                              struct_size;
    uint32_t                              version;
    uint32_t                              m1_isa_id;   /* ISA for M=1 (never NEON_I8MM) */
    uint32_t                              gemm_isa_id; /* ISA for M>=2 (NEON_I8MM if active) */
    uint64_t                              active_features;
    const char*                           m1_name;
    const char*                           gemm_name;
    sph_simd_qx_repack_fast_q8_gemv_fn    fast_q8_gemv_f32;
    sph_simd_qx_repack_fast_q8_gemm_fn    fast_q8_gemm_f32;
    sph_simd_qx_repack_strict_f32_gemm_fn strict_f32_gemm;
} sph_simd_qx_backend_v11b_t;

SPH_STATIC_ASSERT(offsetof(sph_simd_qx_backend_v11b_t, struct_size) == 0U,
                  "sph_simd_qx_backend_v11b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_simd_qx_backend_v11b_t, version) == 4U,
                  "sph_simd_qx_backend_v11b_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_simd_qx_backend_v11b_t) == 64U,
                  "sph_simd_qx_backend_v11b_t must be 64 bytes on 64-bit targets");
#endif

void sph_simd_qx_backend_v11b_init(sph_simd_qx_backend_v11b_t* out_qx);

sph_status_t sph_simd_select_qx_backend_v11b(
    uint64_t                    allowed_isa_mask,
    sph_simd_qx_backend_v11b_t* out_qx,
    sph_error_t*                out_err);

sph_status_t sph_simd_get_qx_backend_by_isa_v11b(
    uint32_t                    isa_id,
    sph_simd_qx_backend_v11b_t* out_qx,
    sph_error_t*                out_err);

/*
 * Configures per-session sliding penalty window `penalty_last_n` (`D-18` / `D-15` extension):
 *   - `0`                         : disables `presence_penalty` / `repeat_penalty` & ring writes.
 *   - `1 .. 4096`                 : pre-allocated circular window of last `W` positional output tokens,
 *                                   deduplicated so each unique ID is penalized strictly once.
 *   - `UINT32_MAX` (`UNBOUNDED`)  : legacy unbounded `committed_seen_bits` (`D-15` default for
 *                                   `SPHUNIF` / `SPH3V30` / `SPH4CPU`; `SPH4F64` defaults to `64`).
 *   - `4097 .. UINT32_MAX - 1`    : fails with `SPH_ERR_INVALID_ARGUMENT`.
 */
sph_status_t sph_runtime_session_set_penalty_window_v11(
    struct sph_runtime_session* session,
    uint32_t                    penalty_last_n,
    sph_error_t*                out_err);

sph_status_t sph_runtime_session_get_penalty_window_v11(
    const struct sph_runtime_session* session,
    uint32_t*                         out_penalty_last_n);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_SIMD_H */
