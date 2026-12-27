/*
 * include/sph/sph_gpu.h — Pure C11 Isolated GPU Backend Table & Dispatch ABI (Step C)
 * ===================================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Normative invariants enforced by this header (D-01, D-02, D-04, D-05, D-08):
 *   - Pure C11 ABI (clean under -std=c11 and -std=c++17 -Wall -Wextra -Werror -Wpedantic)
 *   - Zero platform GPU headers (<Metal/Metal.h>, <cuda_runtime.h>, <cuda.h>), zero C++, zero wchar_t
 *   - Every public input/info struct begins with `uint32_t struct_size; uint32_t version;`
 *   - Plain C function-pointer table isolating Metal and CUDA translation units (LTO OFF)
 *   - Full reentrancy: all pipeline/queue/scratch state lives inside opaque `sph_gpu_device_t*`
 *     (zero mutable `static` state, zero `thread_local`, caller-owned stack `sph_error_t`)
 */

#ifndef SPH_GPU_H
#define SPH_GPU_H

#include "sph/sph_format.h"
#include "sph/sph_reader.h"
#include "sph/sph_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_GPU_ABI_VERSION 1U

/* -------------------------------------------------------------------------- */
/* GPU Backend Identifiers, Bitmasks, and Opaque Device / Buffer Handles      */
/* -------------------------------------------------------------------------- */

typedef enum sph_gpu_backend_kind {
    SPH_GPU_BACKEND_NONE  = 0,
    SPH_GPU_BACKEND_METAL = 1,
    SPH_GPU_BACKEND_CUDA  = 2
} sph_gpu_backend_kind_t;

#define SPH_GPU_BACKEND_MASK_NONE  ((uint32_t)0U)
#define SPH_GPU_BACKEND_MASK_METAL ((uint32_t)1U << 0)
#define SPH_GPU_BACKEND_MASK_CUDA  ((uint32_t)1U << 1)

/* Opaque reentrant GPU device context (owns compiled pipelines, queue/stream, scratch) */
typedef struct sph_gpu_device sph_gpu_device_t;

/* Opaque device-resident memory buffer (VRAM on discrete CUDA, Shared Unified RAM on Metal) */
typedef struct sph_gpu_buffer sph_gpu_buffer_t;

/* -------------------------------------------------------------------------- */
/* Versioned GPU Capabilities & Device Info Structs (`struct_size` + `version`)*/
/* -------------------------------------------------------------------------- */

typedef struct sph_gpu_caps {
    uint32_t struct_size;             /* Initialize to sizeof(sph_gpu_caps_t) */
    uint32_t version;                 /* Initialize to SPH_GPU_ABI_VERSION (1) */
    uint32_t compiled_backends_mask;  /* Bitmask of SPH_GPU_BACKEND_MASK_* built into binary */
    uint32_t available_backends_mask; /* Bitmask of SPH_GPU_BACKEND_MASK_* with >= 1 device */
    uint32_t metal_device_count;      /* Number of Metal GPU devices detected at runtime */
    uint32_t cuda_device_count;       /* Number of CUDA GPU devices detected at runtime */
} sph_gpu_caps_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_caps_t, struct_size) == 0U,
                  "sph_gpu_caps_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_caps_t, version) == 4U,
                  "sph_gpu_caps_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_caps_t, compiled_backends_mask) == 8U,
                  "sph_gpu_caps_t.compiled_backends_mask must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_gpu_caps_t, cuda_device_count) == 20U,
                  "sph_gpu_caps_t.cuda_device_count must be at offset 20");
SPH_STATIC_ASSERT(sizeof(sph_gpu_caps_t) == 24U,
                  "sph_gpu_caps_t must be 24 bytes");

typedef struct sph_gpu_device_info {
    uint32_t struct_size;      /* Initialize to sizeof(sph_gpu_device_info_t) */
    uint32_t version;          /* Initialize to SPH_GPU_ABI_VERSION (1) */
    uint32_t backend_kind;     /* sph_gpu_backend_kind_t */
    uint32_t device_index;     /* 0-based backend-local device index */
    uint32_t unified_memory;   /* 1 if host/GPU share unified physical memory, else 0 */
    uint32_t compute_major;    /* GPU family / SM major version */
    uint32_t compute_minor;    /* GPU family / SM minor version */
    uint32_t simd_width;       /* Native SIMD-group / warp execution width (e.g. 32) */
    uint64_t total_vram_bytes; /* Recommended max working set (Metal) or total global mem (CUDA) */
    uint64_t max_buffer_bytes; /* Maximum single buffer allocation size in bytes */
    char     name[128];        /* NUL-terminated UTF-8 human-readable GPU name */
} sph_gpu_device_info_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_device_info_t, struct_size) == 0U,
                  "sph_gpu_device_info_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_device_info_t, version) == 4U,
                  "sph_gpu_device_info_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_device_info_t, total_vram_bytes) == 32U,
                  "sph_gpu_device_info_t.total_vram_bytes must be at offset 32");
SPH_STATIC_ASSERT(offsetof(sph_gpu_device_info_t, max_buffer_bytes) == 40U,
                  "sph_gpu_device_info_t.max_buffer_bytes must be at offset 40");
SPH_STATIC_ASSERT(offsetof(sph_gpu_device_info_t, name) == 48U,
                  "sph_gpu_device_info_t.name must be at offset 48");
SPH_STATIC_ASSERT(sizeof(sph_gpu_device_info_t) == 176U,
                  "sph_gpu_device_info_t must be 176 bytes");

/* -------------------------------------------------------------------------- */
/* Plain C Function-Pointer Types for Isolated GPU Backends (`D-02 / D-05`)   */
/* -------------------------------------------------------------------------- */

typedef sph_status_t (*sph_gpu_device_count_fn)(
    uint32_t*    out_count,
    sph_error_t* out_err);

typedef sph_status_t (*sph_gpu_get_device_info_fn)(
    uint32_t               device_index,
    sph_gpu_device_info_t* out_info,
    sph_error_t*           out_err);

typedef sph_status_t (*sph_gpu_create_device_fn)(
    uint32_t           device_index,
    sph_gpu_device_t** out_dev,
    sph_error_t*       out_err);

typedef void (*sph_gpu_destroy_device_fn)(
    sph_gpu_device_t* dev);

/* Flushes and blocks until all queued GPU dispatches on `dev` have completed. */
typedef sph_status_t (*sph_gpu_sync_fn)(
    sph_gpu_device_t* dev,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_alloc_buffer_fn)(
    sph_gpu_device_t*  dev,
    size_t             nbytes,
    sph_gpu_buffer_t** out_buf,
    sph_error_t*       out_err);

typedef void (*sph_gpu_free_buffer_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_buffer_t* buf);

typedef sph_status_t (*sph_gpu_copy_h2d_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_buffer_t* dst,
    size_t            dst_offset,
    const void*       src,
    size_t            nbytes,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_copy_d2h_fn)(
    sph_gpu_device_t*       dev,
    void*                   dst,
    const sph_gpu_buffer_t* src,
    size_t                  src_offset,
    size_t                  nbytes,
    sph_error_t*            out_err);

/*
 * GPU Dequantization across all Step A codecs (`RAW` FP32/FP16/BF16, `U4_LUT16`,
 * `I8_SYM` + `UE8M0`, `VQ_SIGN_IDX`, `SPH3_U4_FP16`, `SPH3_I8_FP16`, `SPH4_Q4_G64`,
 * `SPH4_Q3_VQ`, `SPH4_Q8_G64`, depth-1 & depth-2 scales) into row-major `FP32`,
 * applying `RUNTIME` transforms (`FWHT-64`, `RHT_SIGNS-64`) while leaving `BAKED`
 * untouched, and rejecting `UE8M0 E=255` / `FP16 NaN/Inf` with exact `byte_offset`.
 */
typedef sph_status_t (*sph_gpu_dequant_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* desc,
    float*                   out_f32,
    size_t                   out_elem_capacity,
    sph_error_t*             out_err);

/* Batched 6-stage orthonormal FWHT-64 (* 0.125f) on `num_blocks64` contiguous 64-float blocks. */
typedef sph_status_t (*sph_gpu_fwht64_f32_fn)(
    sph_gpu_device_t* dev,
    float*            data,
    size_t            num_blocks64,
    sph_error_t*      out_err);

/* Dense FP32 GEMV (M = 1): y[r] = sum_{c=0..k-1} w[r * ldw + c] * x[c] */
typedef sph_status_t (*sph_gpu_gemv_f32_fn)(
    sph_gpu_device_t* dev,
    const float*      w,
    size_t            ldw,
    const float*      x,
    float*            y,
    size_t            n,
    size_t            k,
    sph_error_t*      out_err);

/* Dense FP32 GEMM (M >= 1): y[row * ldy + col] = sum_{c=0..k-1} x[row * ldx + c] * w[col * ldw + c] */
typedef sph_status_t (*sph_gpu_gemm_f32_fn)(
    sph_gpu_device_t* dev,
    const float*      x,
    size_t            ldx,
    const float*      w,
    size_t            ldw,
    float*            y,
    size_t            ldy,
    size_t            m,
    size_t            n,
    size_t            k,
    sph_error_t*      out_err);

/* Quantized GEMV (M = 1) directly from compressed 2D matrix W [n, k] (`w_desc`). */
typedef sph_status_t (*sph_gpu_qgemv_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const float*             x,
    float*                   y,
    size_t                   n,
    size_t                   k,
    sph_error_t*             out_err);

/* Quantized GEMM (M >= 1) directly from compressed 2D matrix W [n, k] (`w_desc`). */
typedef sph_status_t (*sph_gpu_qgemm_f32_fn)(
    sph_gpu_device_t*        dev,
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
 * Device-resident GPU kernel overloads (`*_buf_f32`):
 * Enqueue execution directly on pre-uploaded `sph_gpu_buffer_t*` handles in
 * VRAM / Unified Memory without per-step host `memcpy`. Call `sync(dev)` (or
 * `copy_d2h`) to await completion across a batch of enqueued layer dispatches.
 * For interleaved/raw codecs (`SPH4_Q4_G64`, `SPH4_Q8_G64`, `RAW`), pass `NULL`
 * for `scale_buf`; pass `NULL` for `rht_sign_buf` unless `RHT_SIGNS` is active.
 */
typedef sph_status_t (*sph_gpu_gemv_buf_f32_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* w_buf,
    size_t                  ldw,
    const sph_gpu_buffer_t* x_buf,
    sph_gpu_buffer_t*       y_buf,
    size_t                  n,
    size_t                  k,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_gemm_buf_f32_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* x_buf,
    size_t                  ldx,
    const sph_gpu_buffer_t* w_buf,
    size_t                  ldw,
    sph_gpu_buffer_t*       y_buf,
    size_t                  ldy,
    size_t                  m,
    size_t                  n,
    size_t                  k,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_qgemv_buf_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    const sph_gpu_buffer_t*  scale_buf,
    const sph_gpu_buffer_t*  rht_sign_buf,
    const sph_gpu_buffer_t*  x_buf,
    sph_gpu_buffer_t*        y_buf,
    size_t                   n,
    size_t                   k,
    sph_error_t*             out_err);

typedef sph_status_t (*sph_gpu_qgemm_buf_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    const sph_gpu_buffer_t*  scale_buf,
    const sph_gpu_buffer_t*  rht_sign_buf,
    const sph_gpu_buffer_t*  x_buf,
    size_t                   ldx,
    sph_gpu_buffer_t*        y_buf,
    size_t                   ldy,
    size_t                   m,
    size_t                   n,
    size_t                   k,
    sph_error_t*             out_err);

/*
 * Deterministic FP32 Top-K selection on GPU (`D-05` discrete selection parity):
 * Non-NaN beats NaN; ties (incl. +0.0 == -0.0 and NaN-vs-NaN) break by smaller
 * index (`idx_a < idx_b`). Guarantees 100% identical IDs vs Scalar CPU judge
 * and between M = 1 and M > 1.
 */
typedef sph_status_t (*sph_gpu_topk_f32_fn)(
    sph_gpu_device_t* dev,
    const float*      scores,
    size_t            ld_scores,
    size_t            m,
    size_t            n,
    size_t            k,
    float*            out_values,
    uint32_t*         out_indices,
    sph_error_t*      out_err);

/* -------------------------------------------------------------------------- */
/* Flat C GPU Backend Function-Pointer Table (`struct_size` + `version` first)*/
/* -------------------------------------------------------------------------- */

typedef struct sph_gpu_backend {
    uint32_t                   struct_size;  /* Initialize to sizeof(sph_gpu_backend_t) */
    uint32_t                   version;      /* Initialize to SPH_GPU_ABI_VERSION (1) */
    uint32_t                   backend_kind; /* sph_gpu_backend_kind_t */
    uint32_t                   reserved0;    /* Zeroed by callee */
    const char*                name;         /* Static ASCII name: "metal" or "cuda" */

    /* Device discovery, lifecycle, and synchronization */
    sph_gpu_device_count_fn    device_count;
    sph_gpu_get_device_info_fn get_device_info;
    sph_gpu_create_device_fn   create_device;
    sph_gpu_destroy_device_fn  destroy_device;
    sph_gpu_sync_fn            sync;

    /* Device memory allocation and transfers */
    sph_gpu_alloc_buffer_fn    alloc_buffer;
    sph_gpu_free_buffer_fn     free_buffer;
    sph_gpu_copy_h2d_fn        copy_h2d;
    sph_gpu_copy_d2h_fn        copy_d2h;

    /* Host-pointer convenience GPU operators (auto-synchronized) */
    sph_gpu_dequant_f32_fn     dequant_f32;
    sph_gpu_fwht64_f32_fn      fwht64_f32;
    sph_gpu_gemv_f32_fn        gemv_f32;
    sph_gpu_gemm_f32_fn        gemm_f32;
    sph_gpu_qgemv_f32_fn       qgemv_f32;
    sph_gpu_qgemm_f32_fn       qgemm_f32;

    /* Device-resident GPU buffer operators (queue-pipelined until sync/d2h) */
    sph_gpu_gemv_buf_f32_fn    gemv_buf_f32;
    sph_gpu_gemm_buf_f32_fn    gemm_buf_f32;
    sph_gpu_qgemv_buf_f32_fn   qgemv_buf_f32;
    sph_gpu_qgemm_buf_f32_fn   qgemm_buf_f32;

    /* Discrete deterministic top-k operator */
    sph_gpu_topk_f32_fn        topk_f32;
} sph_gpu_backend_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, struct_size) == 0U,
                  "sph_gpu_backend_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, version) == 4U,
                  "sph_gpu_backend_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, backend_kind) == 8U,
                  "sph_gpu_backend_t.backend_kind must be at offset 8");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, name) == 16U,
                  "sph_gpu_backend_t.name must be at offset 16 on 64-bit targets");
SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, device_count) == 24U,
                  "sph_gpu_backend_t.device_count must be at offset 24 on 64-bit targets");
SPH_STATIC_ASSERT(offsetof(sph_gpu_backend_t, topk_f32) == 176U,
                  "sph_gpu_backend_t.topk_f32 must be at offset 176 on 64-bit targets");
SPH_STATIC_ASSERT(sizeof(sph_gpu_backend_t) == 184U,
                  "sph_gpu_backend_t must be 184 bytes on 64-bit targets");
#endif

/* -------------------------------------------------------------------------- */
/* Struct Initializers, Runtime GPU Dispatch, and Reader Decode Bridge        */
/* -------------------------------------------------------------------------- */

void sph_gpu_caps_init(sph_gpu_caps_t* caps);
void sph_gpu_device_info_init(sph_gpu_device_info_t* info);
void sph_gpu_backend_init(sph_gpu_backend_t* backend);

/* Probes compiled and runtime-available Metal and CUDA GPU backends. */
sph_status_t sph_gpu_detect_caps(
    sph_gpu_caps_t* out_caps,
    sph_error_t*    out_err);

/*
 * Populates `out_backend` for `SPH_GPU_BACKEND_METAL` or `SPH_GPU_BACKEND_CUDA`.
 * Returns `SPH_ERR_UNSUPPORTED_FEATURE` if the requested backend was not compiled
 * into this binary or if 0 hardware devices are available at runtime (`D-08`).
 */
sph_status_t sph_gpu_get_backend(
    uint32_t           backend_kind,
    sph_gpu_backend_t* out_backend,
    sph_error_t*       out_err);

/* Convenience wrapper executing `backend->dequant_f32` on `reader`'s `tensor_id`. */
sph_status_t sph_gpu_decode_reader_tensor_f32(
    const sph_gpu_backend_t* backend,
    sph_gpu_device_t*        dev,
    const sph_reader_t*      reader,
    uint32_t                 tensor_id,
    float*                   out_f32,
    size_t                   out_elem_capacity,
    sph_error_t*             out_err);

/* -------------------------------------------------------------------------- */
/* Phase P2 (`v1.2a-GPU-Sprint`) Strictly Additive C11 ABI Extension (`D-19`) */
/*                                                                            */
/* All new structs and signatures use strictly fixed-width types (`uint32_t`, */
/* `uint64_t`, `float`, pointers; NO `enum`, `long`, or `size_t`) for Windows */
/* LLP64 and 32-bit ABI stability. Frozen v1.0.1 structs above are unchanged. */
/* -------------------------------------------------------------------------- */

#define SPH_GPU_OPS_V12_ABI_VERSION 1U

/* 3-bit device error flag bitmask (`d_err_flag` atomic OR) */
#define SPH_GPU_ERR_BIT_NONE             0U
#define SPH_GPU_ERR_BIT_INVALID_SCALE    (1U << 0) /* 0x1: NaN/Inf scale */
#define SPH_GPU_ERR_BIT_SCHEMA_VIOLATION (1U << 1) /* 0x2: invalid RAW_I8 RHT sign */
#define SPH_GPU_ERR_BIT_RANGE_OOB        (1U << 2) /* 0x4: dynamic tok_id/pos OOB */

/* v1.2 capability flags reported in `sph_gpu_ops_v12_t.caps_flags` */
#define SPH_GPU_V12_CAP_NONE             0U
#define SPH_GPU_V12_CAP_NATIVE_Q5Q6      (1U << 0)
#define SPH_GPU_V12_CAP_BUF_OFFSET_QGEMM (1U << 1)
#define SPH_GPU_V12_CAP_RESIDENT_GRAPH   (1U << 2)
#define SPH_GPU_V12_CAP_CUDA_GRAPH       (1U << 3)
#define SPH_GPU_V12_CAP_VRAM_SWIZZLE     (1U << 4)

/* Flags for `qgemv_buf_off_f32` / `qgemm_buf_off_f32` */
#define SPH_GPU_QGEMM_FLAG_NONE           0U
#define SPH_GPU_QGEMM_FLAG_SKIP_TRANSFORM (1U << 0) /* x_buf already rotated by FWHT-64 */
#define SPH_GPU_QGEMM_FLAG_ACCUMULATE     (1U << 1) /* y += W * x (fused residual add) */
#define SPH_GPU_QGEMM_FLAG_SWIZZLED_QX    (1U << 2) /* ephemeral intra-session swizzled Q5/Q6 */
#define SPH_GPU_QGEMM_FLAG_TURBO_FP16     (1U << 3) /* opt-in FP16 MMA / Tensor Core (FP32 accum) */
#define SPH_GPU_QGEMM_FLAG_SWIZZLED_U4I8  (1U << 4) /* ephemeral intra-session swizzled U4_LUT16 / I8_SYM */

/* Internal v19 (`v2.0-turbo`) GPU capability bitflags */
#define SPH_GPU_V19_CAP_NONE              0U
#define SPH_GPU_V19_CAP_TURBO_FP16        (1U << 0)
#define SPH_GPU_V19_CAP_ASR_SPLITKV       (1U << 1)
#define SPH_GPU_V19_CAP_ASR_SELECT_TOK    (1U << 2)
#define SPH_GPU_V19_CAP_U4I8_SWIZZLE      (1U << 3)
#define SPH_GPU_V19_CAP_COHERE_SUBSAMPLER (1U << 4)

/* Flags for `swiglu_f32` */
#define SPH_GPU_SWIGLU_FLAG_NONE          0U
#define SPH_GPU_SWIGLU_FLAG_FAST_EXP_POLY (1U << 0) /* q35_fast_exp_poly_f32 parity */
#define SPH_GPU_SWIGLU_FLAG_FUSE_FWHT64   (1U << 1) /* apply FWHT-64 in-place to output */

/* Flags for `gqa_attn_f32` */
#define SPH_GPU_GQA_FLAG_NONE             0U
#define SPH_GPU_GQA_FLAG_HAS_GATE         (1U << 0) /* sigmoid gate multiply (Qwen3.5) */
#define SPH_GPU_GQA_FLAG_HAS_SINKS        (1U << 1) /* learned per-head softmax sink logit */
#define SPH_GPU_GQA_FLAG_FAST_EXP_POLY    (1U << 2) /* q35_fast_exp_poly_f32 softmax & gate */

/* Mask kinds for `sph_gpu_gqa_params_v12_t.mask_kind` */
#define SPH_GPU_MASK_CAUSAL  0U
#define SPH_GPU_MASK_SLIDING 1U
#define SPH_GPU_MASK_CHUNK   2U

/* Opaque backend-owned captured execution graph handle (CUDA Graph `FULL + M=1`) */
typedef struct sph_gpu_graph sph_gpu_graph_t;

/* Fixed-layout 64-byte device control block for dynamic `M = 1` resident steps */
typedef struct sph_gpu_step_ctrl_v12 {
    uint32_t tok_id;
    uint32_t pos;
    uint32_t max_seq;
    uint32_t vocab_size;
    uint32_t shadow_lo;
    uint32_t shadow_hi;
    uint32_t conv_head;
    uint32_t step_parity;
    uint32_t rope_axes[8];
} sph_gpu_step_ctrl_v12_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_step_ctrl_v12_t) == 64U,
                  "sph_gpu_step_ctrl_v12_t must be 64 bytes");

typedef struct sph_gpu_rope_kv_params_v12 {
    uint32_t m;
    uint32_t base_pos;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t q_stride;
    uint32_t wq_has_gate;
    uint32_t qk_norm_add_one;
    uint32_t rope_interleaved;
    float    rms_eps;
    uint32_t max_seq;
} sph_gpu_rope_kv_params_v12_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_rope_kv_params_v12_t) == 48U,
                  "sph_gpu_rope_kv_params_v12_t must be 48 bytes");

typedef struct sph_gpu_gqa_params_v12 {
    uint32_t m;
    uint32_t base_pos;
    uint32_t max_seq;
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t mask_kind;
    uint32_t window_len;
    uint32_t includes_current;
    uint32_t shadow_lo;
    uint32_t shadow_hi;
    uint32_t flags;
    float    attn_scale;
    uint32_t reserved0;
} sph_gpu_gqa_params_v12_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_gqa_params_v12_t) == 56U,
                  "sph_gpu_gqa_params_v12_t must be 56 bytes");

typedef struct sph_gpu_dn_conv_params_v12 {
    uint32_t m;
    uint32_t dn_qkv_dim;
    uint32_t dn_qdim;
    uint32_t dn_key_heads;
    uint32_t dn_hd;
    uint32_t conv_k;
    uint32_t conv_ring_cap;
    uint32_t conv_head;
    float    rms_eps;
    float    dn_q_scale;
    uint32_t use_alt_hist;
    uint32_t reserved0;
} sph_gpu_dn_conv_params_v12_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_dn_conv_params_v12_t) == 48U,
                  "sph_gpu_dn_conv_params_v12_t must be 48 bytes");

typedef struct sph_gpu_dn_step_params_v12 {
    uint32_t m;
    uint32_t dn_qkv_dim;
    uint32_t dn_qdim;
    uint32_t dn_odim;
    uint32_t dn_key_heads;
    uint32_t dn_val_heads;
    uint32_t dn_hd;
    uint32_t step_parity;
    uint32_t use_pingpong;
    float    rms_eps;
    uint32_t flags;
    uint32_t reserved0;
} sph_gpu_dn_step_params_v12_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_dn_step_params_v12_t) == 48U,
                  "sph_gpu_dn_step_params_v12_t must be 48 bytes");

typedef sph_status_t (*sph_gpu_clear_err_flag_v12_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_buffer_t* err_buf,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_read_err_flag_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* err_buf,
    uint32_t*               out_mask,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_begin_batch_v12_fn)(
    sph_gpu_device_t* dev,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_end_batch_v12_fn)(
    sph_gpu_device_t* dev,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_zero_buf_v12_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_buffer_t* dst_buf,
    uint64_t          byte_offset,
    uint64_t          nbytes,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_copy_buf_d2d_v12_fn)(
    sph_gpu_device_t*       dev,
    sph_gpu_buffer_t*       dst_buf,
    uint64_t                dst_offset,
    const sph_gpu_buffer_t* src_buf,
    uint64_t                src_offset,
    uint64_t                nbytes,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_qgemv_buf_off_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    uint64_t                 w_offset,
    const sph_gpu_buffer_t*  scale_buf,
    uint64_t                 scale_offset,
    const sph_gpu_buffer_t*  rht_sign_buf,
    uint64_t                 rht_offset,
    const sph_gpu_buffer_t*  x_buf,
    uint64_t                 x_offset,
    sph_gpu_buffer_t*        y_buf,
    uint64_t                 y_offset,
    sph_gpu_buffer_t*        x_rot_scratch,
    uint32_t                 n,
    uint32_t                 k,
    uint32_t                 flags,
    sph_gpu_buffer_t*        err_buf,
    sph_error_t*             out_err);

typedef sph_status_t (*sph_gpu_qgemm_buf_off_f32_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    uint64_t                 w_offset,
    const sph_gpu_buffer_t*  scale_buf,
    uint64_t                 scale_offset,
    const sph_gpu_buffer_t*  rht_sign_buf,
    uint64_t                 rht_offset,
    const sph_gpu_buffer_t*  x_buf,
    uint64_t                 x_offset,
    uint32_t                 ldx,
    sph_gpu_buffer_t*        y_buf,
    uint64_t                 y_offset,
    uint32_t                 ldy,
    sph_gpu_buffer_t*        x_rot_scratch,
    uint32_t                 m,
    uint32_t                 n,
    uint32_t                 k,
    uint32_t                 flags,
    sph_gpu_buffer_t*        err_buf,
    sph_error_t*             out_err);

typedef sph_status_t (*sph_gpu_prepare_qx_swizzle_v12_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  raw_w_buf,
    sph_gpu_buffer_t**       out_swizzled_buf,
    sph_error_t*             out_err);

typedef sph_status_t (*sph_gpu_prologue_check_ctrl_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* ctrl_buf,
    sph_gpu_buffer_t*       err_buf,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_embed_lookup_f32_v12_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* emb_desc,
    const sph_gpu_buffer_t*  w_buf,
    const sph_gpu_buffer_t*  scale_buf,
    const sph_gpu_buffer_t*  rht_sign_buf,
    const sph_gpu_buffer_t*  tok_ids_buf,
    uint64_t                 tok_ids_byte_offset,
    sph_gpu_buffer_t*        out_h_buf,
    uint32_t                 m,
    uint32_t                 d_model,
    uint32_t                 apply_output_fwht64,
    sph_gpu_buffer_t*        err_buf,
    sph_error_t*             out_err);

typedef sph_status_t (*sph_gpu_rmsnorm_f32_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* x_buf,
    const sph_gpu_buffer_t* weight_buf,
    sph_gpu_buffer_t*       out_norm_buf,
    sph_gpu_buffer_t*       out_fwht_buf,
    uint32_t                m,
    uint32_t                d,
    float                   eps,
    uint32_t                add_unit_weight,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_fwht64_buf_f32_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* in_buf,
    sph_gpu_buffer_t*       out_buf,
    uint32_t                num_blocks_64,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_vec_add_f32_v12_fn)(
    sph_gpu_device_t*       dev,
    sph_gpu_buffer_t*       dst_buf,
    uint64_t                dst_byte_offset,
    const sph_gpu_buffer_t* src_buf,
    uint64_t                src_byte_offset,
    uint32_t                count,
    float                   src_scale,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_swiglu_f32_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* gate_buf,
    uint64_t                gate_byte_offset,
    const sph_gpu_buffer_t* up_buf,
    uint64_t                up_byte_offset,
    sph_gpu_buffer_t*       out_buf,
    uint64_t                out_byte_offset,
    uint32_t                m,
    uint32_t                d_ffn,
    uint32_t                flags,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_rope_kv_append_f32_v12_fn)(
    sph_gpu_device_t*                   dev,
    const sph_gpu_rope_kv_params_v12_t* params,
    const sph_gpu_buffer_t*             ctrl_buf,
    const sph_gpu_buffer_t*             q_in_buf,
    const sph_gpu_buffer_t*             k_in_buf,
    const sph_gpu_buffer_t*             v_in_buf,
    const sph_gpu_buffer_t*             q_norm_w_buf,
    const sph_gpu_buffer_t*             k_norm_w_buf,
    const sph_gpu_buffer_t*             rope_cs_buf,
    sph_gpu_buffer_t*                   q_out_buf,
    sph_gpu_buffer_t*                   gate_out_buf,
    sph_gpu_buffer_t*                   k_cache_buf,
    sph_gpu_buffer_t*                   v_cache_buf,
    sph_gpu_buffer_t*                   err_buf,
    sph_error_t*                        out_err);

typedef sph_status_t (*sph_gpu_gqa_attn_f32_v12_fn)(
    sph_gpu_device_t*               dev,
    const sph_gpu_gqa_params_v12_t* params,
    const sph_gpu_buffer_t*         ctrl_buf,
    const sph_gpu_buffer_t*         q_buf,
    const sph_gpu_buffer_t*         k_cache_buf,
    const sph_gpu_buffer_t*         v_cache_buf,
    const sph_gpu_buffer_t*         gate_buf,
    const sph_gpu_buffer_t*         sinks_buf,
    sph_gpu_buffer_t*               att_out_buf,
    sph_gpu_buffer_t*               err_buf,
    sph_error_t*                    out_err);

typedef sph_status_t (*sph_gpu_deltanet_conv_norm_f32_v12_fn)(
    sph_gpu_device_t*                   dev,
    const sph_gpu_dn_conv_params_v12_t* params,
    const sph_gpu_buffer_t*             ctrl_buf,
    const sph_gpu_buffer_t*             qkv_in_buf,
    const sph_gpu_buffer_t*             conv_w_buf,
    sph_gpu_buffer_t*                   conv_hist_buf,
    sph_gpu_buffer_t*                   conv_hist_alt,
    sph_gpu_buffer_t*                   conv_out_buf,
    sph_error_t*                        out_err);

typedef sph_status_t (*sph_gpu_deltanet_step_f32_v12_fn)(
    sph_gpu_device_t*                   dev,
    const sph_gpu_dn_step_params_v12_t* params,
    const sph_gpu_buffer_t*             ctrl_buf,
    const sph_gpu_buffer_t*             conv_out_buf,
    const sph_gpu_buffer_t*             a_buf,
    const sph_gpu_buffer_t*             b_buf,
    const sph_gpu_buffer_t*             z_buf,
    const sph_gpu_buffer_t*             neg_exp_a_buf,
    const sph_gpu_buffer_t*             dt_bias_buf,
    const sph_gpu_buffer_t*             la_norm_buf,
    sph_gpu_buffer_t*                   s_buf_0,
    sph_gpu_buffer_t*                   s_buf_1,
    sph_gpu_buffer_t*                   core_scratch,
    sph_gpu_buffer_t*                   att_out_buf,
    sph_gpu_buffer_t*                   err_buf,
    sph_error_t*                        out_err);

typedef sph_status_t (*sph_gpu_argmax_buf_f32_v12_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* logits_buf,
    uint64_t                logits_byte_offset,
    uint32_t                n,
    sph_gpu_buffer_t*       out_idx_buf,
    sph_gpu_buffer_t*       out_val_buf,
    sph_error_t*            out_err);

typedef sph_status_t (*sph_gpu_graph_begin_capture_v12_fn)(
    sph_gpu_device_t* dev,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_graph_end_capture_v12_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_graph_t** out_graph,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_graph_launch_v12_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_graph_t*  graph,
    sph_error_t*      out_err);

typedef void (*sph_gpu_graph_destroy_v12_fn)(
    sph_gpu_device_t* dev,
    sph_gpu_graph_t*  graph);

typedef struct sph_gpu_ops_v12 {
    uint32_t struct_size;  /* Initialize to sizeof(sph_gpu_ops_v12_t) */
    uint32_t version;      /* Initialize to SPH_GPU_OPS_V12_ABI_VERSION (1U) */
    uint32_t backend_kind; /* SPH_GPU_BACKEND_METAL or SPH_GPU_BACKEND_CUDA */
    uint32_t caps_flags;   /* Bitmask of SPH_GPU_V12_CAP_* */

    sph_gpu_clear_err_flag_v12_fn          clear_err_flag;
    sph_gpu_read_err_flag_v12_fn           read_err_flag;
    sph_gpu_begin_batch_v12_fn             begin_batch;
    sph_gpu_end_batch_v12_fn               end_batch;
    sph_gpu_zero_buf_v12_fn                zero_buf;
    sph_gpu_copy_buf_d2d_v12_fn            copy_buf_d2d;
    sph_gpu_qgemv_buf_off_f32_fn           qgemv_buf_off_f32;
    sph_gpu_qgemm_buf_off_f32_fn           qgemm_buf_off_f32;
    sph_gpu_prepare_qx_swizzle_v12_fn      prepare_qx_swizzle_buf;
    sph_gpu_prologue_check_ctrl_v12_fn     prologue_check_ctrl;
    sph_gpu_embed_lookup_f32_v12_fn        embed_lookup_f32;
    sph_gpu_rmsnorm_f32_v12_fn             rmsnorm_f32;
    sph_gpu_fwht64_buf_f32_v12_fn          fwht64_buf_f32;
    sph_gpu_vec_add_f32_v12_fn             vec_add_f32;
    sph_gpu_swiglu_f32_v12_fn              swiglu_f32;
    sph_gpu_rope_kv_append_f32_v12_fn      rope_kv_append_f32;
    sph_gpu_gqa_attn_f32_v12_fn            gqa_attn_f32;
    sph_gpu_deltanet_conv_norm_f32_v12_fn  deltanet_conv_norm_f32;
    sph_gpu_deltanet_step_f32_v12_fn       deltanet_step_f32;
    sph_gpu_argmax_buf_f32_v12_fn          argmax_buf_f32;
    sph_gpu_graph_begin_capture_v12_fn     graph_begin_capture;
    sph_gpu_graph_end_capture_v12_fn       graph_end_capture;
    sph_gpu_graph_launch_v12_fn            graph_launch;
    sph_gpu_graph_destroy_v12_fn           graph_destroy;
} sph_gpu_ops_v12_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, struct_size) == 0U,
                  "sph_gpu_ops_v12_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, version) == 4U,
                  "sph_gpu_ops_v12_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, backend_kind) == 8U,
                  "sph_gpu_ops_v12_t.backend_kind must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, caps_flags) == 12U,
                  "sph_gpu_ops_v12_t.caps_flags must be at offset 12");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, clear_err_flag) == 16U,
                  "sph_gpu_ops_v12_t.clear_err_flag must be at offset 16 on 64-bit targets");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12_t, graph_destroy) == 200U,
                  "sph_gpu_ops_v12_t.graph_destroy must be at offset 200 on 64-bit targets");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v12_t) == 208U,
                  "sph_gpu_ops_v12_t must be 208 bytes on 64-bit targets");
#endif

void sph_gpu_ops_v12_init(sph_gpu_ops_v12_t* ops);

sph_status_t sph_gpu_get_ops_v12(
    uint32_t           backend_kind,
    sph_gpu_ops_v12_t* out_ops,
    sph_error_t*       out_err);

/* ========================================================================== */
/* Phase P3a (`v1.2b-Speculative-MTP`) Additive GPU Speculative Extension     */
/* ========================================================================== */
/*
 * Strictly additive per `D-20`: frozen v1.0.1 / v1.1 / v1.2a structs remain
 * byte-identical. Uses exclusively fixed-width C11 types (`uint32_t`,
 * `uint64_t`, `float`, pointers — zero `enum`, `long`, `bool`, or `size_t`).
 */

#define SPH_GPU_OPS_V12B_ABI_VERSION 1U

/* Bitmask for `sph_gpu_ops_v12b_t.caps_flags` */
#define SPH_GPU_V12B_CAP_NONE               0U
#define SPH_GPU_V12B_CAP_INDEXED_QGEMV      (1U << 0) /* Indexed draft_vocab lm_head QGEMV */
#define SPH_GPU_V12B_CAP_DN_SPEC_REPLAY     (1U << 1) /* Speculative GDN conv/trace/replay */
#define SPH_GPU_V12B_CAP_BATCH_INV_VERIFY   (1U << 2) /* Batch-invariant K-reduction verify QGEMM */

typedef struct sph_gpu_dn_replay_params_v12b {
    uint32_t n_replay;      /* Steps to replay from s_base -> s_out (0..M) */
    uint32_t dn_qkv_dim;    /* 2 * dn_qdim + dn_odim */
    uint32_t dn_qdim;       /* dn_key_heads * dn_hd */
    uint32_t dn_odim;       /* dn_val_heads * dn_hd */
    uint32_t dn_key_heads;
    uint32_t dn_val_heads;
    uint32_t dn_hd;
    uint32_t reserved0;
} sph_gpu_dn_replay_params_v12b_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_dn_replay_params_v12b_t) == 32U,
                  "sph_gpu_dn_replay_params_v12b_t must be 32 bytes");

/* Compact FP32 trace record size per GDN step: `[q_norm | k_norm | v | g_decay | beta]` */
static inline uint64_t sph_gpu_dn_trace_step_bytes_v12b(uint32_t dn_qkv_dim,
                                                        uint32_t dn_val_heads) {
    return ((uint64_t)dn_qkv_dim + 2ULL * (uint64_t)dn_val_heads) * (uint64_t)sizeof(float);
}

/*
 * Indexed row-subset QGEMV (`M = 1`): computes `y[i] = dot(W[row_ids[i], :], x)`
 * for `i in [0, num_rows)`. Device kernel checks `row_ids[i] < w_desc->shape[0]`
 * and records `0x4U` (`SPH_ERR_RANGE_OUT_OF_BOUNDS`) in `err_buf` on OOB.
 */
typedef sph_status_t (*sph_gpu_qgemv_indexed_rows_f32_v12b_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    uint64_t                 w_offset,
    const sph_gpu_buffer_t*  scale_buf,
    uint64_t                 scale_offset,
    const sph_gpu_buffer_t*  rht_sign_buf,
    uint64_t                 rht_offset,
    const sph_gpu_buffer_t*  row_ids_buf,
    uint64_t                 row_ids_byte_offset,
    const sph_gpu_buffer_t*  x_buf,
    uint64_t                 x_offset,
    sph_gpu_buffer_t*        y_buf,
    uint64_t                 y_offset,
    sph_gpu_buffer_t*        x_rot_scratch,
    uint32_t                 num_rows,
    uint32_t                 k,
    uint32_t                 flags,
    sph_gpu_buffer_t*        err_buf,
    sph_error_t*             out_err);

/*
 * Speculative causal Conv1D + SiLU + Q/K L2 norm: writes `qkv_in[0..M-1]` into
 * ring slots `(conv_head + m) % conv_ring_cap` without touching the `conv_k - 1`
 * pre-verify history taps (`conv_ring_cap >= (conv_k - 1) + m`).
 */
typedef sph_status_t (*sph_gpu_deltanet_conv_spec_f32_v12b_fn)(
    sph_gpu_device_t*                   dev,
    const sph_gpu_dn_conv_params_v12_t* params,
    const sph_gpu_buffer_t*             qkv_in_buf,
    const sph_gpu_buffer_t*             conv_w_buf,
    sph_gpu_buffer_t*                   conv_hist_buf,
    sph_gpu_buffer_t*                   conv_out_buf,
    sph_gpu_buffer_t*                   err_buf,
    sph_error_t*                        out_err);

/*
 * Speculative `GatedDeltaNet` recurrence + post-norm gate recording compact
 * FP32 per-step trace `[q_norm, k_norm, v, g_decay, beta]` into `trace_buf`.
 */
typedef sph_status_t (*sph_gpu_deltanet_step_trace_f32_v12b_fn)(
    sph_gpu_device_t*                   dev,
    const sph_gpu_dn_step_params_v12_t* params,
    const sph_gpu_buffer_t*             conv_out_buf,
    const sph_gpu_buffer_t*             a_buf,
    const sph_gpu_buffer_t*             b_buf,
    const sph_gpu_buffer_t*             z_buf,
    const sph_gpu_buffer_t*             neg_exp_a_buf,
    const sph_gpu_buffer_t*             dt_bias_buf,
    const sph_gpu_buffer_t*             la_norm_buf,
    sph_gpu_buffer_t*                   s_buf_0,
    sph_gpu_buffer_t*                   s_buf_1,
    sph_gpu_buffer_t*                   core_scratch,
    sph_gpu_buffer_t*                   att_out_buf,
    sph_gpu_buffer_t*                   trace_buf,
    uint64_t                            trace_byte_offset,
    sph_gpu_buffer_t*                   err_buf,
    sph_error_t*                        out_err);

/*
 * Exact `0 ULP` FP32 checkpoint-replay of `0 .. n_replay - 1` steps from
 * `s_base_buf` into `s_out_buf` using recorded trace (zero algebraic inversion).
 */
typedef sph_status_t (*sph_gpu_deltanet_replay_f32_v12b_fn)(
    sph_gpu_device_t*                      dev,
    const sph_gpu_dn_replay_params_v12b_t* params,
    const sph_gpu_buffer_t*                trace_buf,
    uint64_t                               trace_byte_offset,
    const sph_gpu_buffer_t*                s_base_buf,
    sph_gpu_buffer_t*                      s_out_buf,
    sph_gpu_buffer_t*                      err_buf,
    sph_error_t*                           out_err);

/*
 * Batch-invariant speculative `verify(M)` QGEMM matching `*_gemv_m1` per-token
 * K-reduction order while streaming each weight block from VRAM once for all M.
 */
typedef sph_status_t (*sph_gpu_qgemm_verify_f32_v12b_fn)(
    sph_gpu_device_t*        dev,
    const sph_tensor_desc_t* w_desc,
    const sph_gpu_buffer_t*  w_buf,
    uint64_t                 w_offset,
    const sph_gpu_buffer_t*  scale_buf,
    uint64_t                 scale_offset,
    const sph_gpu_buffer_t*  rht_sign_buf,
    uint64_t                 rht_offset,
    const sph_gpu_buffer_t*  x_buf,
    uint64_t                 x_offset,
    uint32_t                 ldx,
    sph_gpu_buffer_t*        y_buf,
    uint64_t                 y_offset,
    uint32_t                 ldy,
    sph_gpu_buffer_t*        x_rot_scratch,
    uint32_t                 m,
    uint32_t                 n,
    uint32_t                 k,
    uint32_t                 flags,
    sph_gpu_buffer_t*        err_buf,
    sph_error_t*             out_err);

typedef struct sph_gpu_ops_v12b {
    uint32_t struct_size;  /* Initialize to sizeof(sph_gpu_ops_v12b_t) */
    uint32_t version;      /* Initialize to SPH_GPU_OPS_V12B_ABI_VERSION (1U) */
    uint32_t backend_kind; /* SPH_GPU_BACKEND_METAL or SPH_GPU_BACKEND_CUDA */
    uint32_t caps_flags;   /* Bitmask of SPH_GPU_V12B_CAP_* */

    sph_gpu_qgemv_indexed_rows_f32_v12b_fn  qgemv_indexed_rows_f32;
    sph_gpu_deltanet_conv_spec_f32_v12b_fn  deltanet_conv_spec_f32;
    sph_gpu_deltanet_step_trace_f32_v12b_fn deltanet_step_trace_f32;
    sph_gpu_deltanet_replay_f32_v12b_fn     deltanet_replay_f32;
    sph_gpu_qgemm_verify_f32_v12b_fn        qgemm_verify_f32;
} sph_gpu_ops_v12b_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, struct_size) == 0U,
                  "sph_gpu_ops_v12b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, version) == 4U,
                  "sph_gpu_ops_v12b_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, backend_kind) == 8U,
                  "sph_gpu_ops_v12b_t.backend_kind must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, caps_flags) == 12U,
                  "sph_gpu_ops_v12b_t.caps_flags must be at offset 12");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, qgemv_indexed_rows_f32) == 16U,
                  "sph_gpu_ops_v12b_t.qgemv_indexed_rows_f32 must be at offset 16 on 64-bit targets");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12b_t, qgemm_verify_f32) == 48U,
                  "sph_gpu_ops_v12b_t.qgemm_verify_f32 must be at offset 48 on 64-bit targets");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v12b_t) == 56U,
                  "sph_gpu_ops_v12b_t must be 56 bytes on 64-bit targets");
#endif

void sph_gpu_ops_v12b_init(sph_gpu_ops_v12b_t* ops);

sph_status_t sph_gpu_get_ops_v12b(
    uint32_t            backend_kind,
    sph_gpu_ops_v12b_t* out_ops,
    sph_error_t*        out_err);

/* -------------------------------------------------------------------------- */
/* Phase P3b (`v1.2c` Compressed KV, Cached CAT(0) 1-Pole & Sparse GQA Ops)   */
/* Strictly additive fixed-width C11 ABI (`D-21`). Zero edits to frozen       */
/* `sph_gpu_ops_v12_t` (`208 B`) or `sph_gpu_ops_v12b_t` (`56 B`).            */
/* -------------------------------------------------------------------------- */

#define SPH_GPU_OPS_V12C_ABI_VERSION  1U
#define SPH_GPU_V12C_CAP_NONE         0U
#define SPH_GPU_V12C_CAP_COMP_KV      (1U << 0)
#define SPH_GPU_V12C_CAP_CAT0_POLE_H  (1U << 1)
#define SPH_GPU_V12C_CAP_SPARSE_GQA   (1U << 2)

/* `sph_gpu_kv_append_params_v12c_t.flags` */
#define SPH_GPU_V12C_APPEND_NONE             0U
#define SPH_GPU_V12C_APPEND_RECORD_VR_NORMS  (1U << 0)
#define SPH_GPU_V12C_APPEND_STAGE_PREROPE_K  (1U << 1)
#define SPH_GPU_V12C_APPEND_IS_SPEC_VERIFY   (1U << 2)
#define SPH_GPU_V12C_APPEND_V_FWHT64         (1U << 3)

/* `cat0_score_select_f32` `q_flags` */
#define SPH_GPU_V12C_CAT0_QFLAG_NONE          0U
#define SPH_GPU_V12C_CAT0_QFLAG_APPLY_FWHT64  (1U << 0)
#define SPH_GPU_V12C_CAT0_QFLAG_QPOOL4        (1U << 1)
#define SPH_GPU_V12C_CAT0_QFLAG_FAST_POLY     (1U << 2)

/* `sph_gpu_gqa_comp_params_v12c_t.flags` */
#define SPH_GPU_V12C_GQA_NONE                 0U
#define SPH_GPU_V12C_GQA_USE_FWHT64           (1U << 0)
#define SPH_GPU_V12C_GQA_WQ_HAS_GATE          (1U << 1)
#define SPH_GPU_V12C_GQA_HAS_SINKS            (1U << 2)
#define SPH_GPU_V12C_GQA_SPARSE               (1U << 3)
#define SPH_GPU_V12C_GQA_SHADOW               (1U << 4)
#define SPH_GPU_V12C_GQA_SPLIT_ALPHA_NOPE     (1U << 5)
#define SPH_GPU_V12C_GQA_FAST_POLY            (1U << 6)
#define SPH_GPU_V12C_GQA_V_FWHT64             (1U << 7)
#define SPH_GPU_V12C_GQA_INCLUDES_CURRENT     (1U << 8)

typedef struct sph_gpu_kv_append_params_v12c {
    uint32_t m_tokens;        /* offset  0 */
    uint32_t pos_base;        /* offset  4 */
    uint32_t max_seq;         /* offset  8 */
    uint32_t n_kv_heads;      /* offset 12 */
    uint32_t head_dim;        /* offset 16 */
    uint32_t rotary_dim;      /* offset 20: layer_rotary_dim */
    uint32_t nope_dim;        /* offset 24: head_dim - layer_rotary_dim */
    uint32_t k_codec;         /* offset 28 */
    uint32_t v_codec;         /* offset 32 */
    uint32_t rope_codec;      /* offset 36 */
    uint32_t rope_layout;     /* offset 40: PREFIX=1 | SUFFIX=2 */
    uint32_t group_size;      /* offset 44: 32 | 64 */
    uint32_t use_fwht64;      /* offset 48: 0 | 1 */
    uint32_t flags;           /* offset 52: SPH_GPU_V12C_APPEND_* */
    uint32_t vr_calib_tokens; /* offset 56 */
    uint32_t stage_cap;       /* offset 60: G + (K_max + 1) */
    uint32_t stage_offset;    /* offset 64: 0 on eval, G on spec_verify */
    uint32_t reserved0;       /* offset 68 */
} sph_gpu_kv_append_params_v12c_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_kv_append_params_v12c_t) == 72U,
                  "sph_gpu_kv_append_params_v12c_t must be 72 bytes");

typedef struct sph_gpu_cat0_params_v12c {
    uint32_t blk_start_or_qpos;   /* offset  0 */
    uint32_t blk_end_or_ready;    /* offset  4 */
    uint32_t group_size;          /* offset  8: 64U */
    uint32_t n_heads;             /* offset 12 */
    uint32_t n_kv_heads;          /* offset 16 */
    uint32_t pole_dim;            /* offset 20: layer_nope_dim > 0 ? layer_nope_dim : head_dim */
    uint32_t sink_tokens;         /* offset 24 */
    uint32_t local_tokens;        /* offset 28 */
    uint32_t topk_blocks;         /* offset 32 */
    uint32_t max_selected_blocks; /* offset 36: B_total */
    float    rmax;                /* offset 40: 0.96f */
    float    attn_scale;          /* offset 44 */
} sph_gpu_cat0_params_v12c_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_cat0_params_v12c_t) == 48U,
                  "sph_gpu_cat0_params_v12c_t must be 48 bytes");

typedef struct sph_gpu_gqa_comp_params_v12c {
    uint32_t m_tokens;        /* offset  0 */
    uint32_t pos_base;        /* offset  4 */
    uint32_t max_seq;         /* offset  8 */
    uint32_t n_heads;         /* offset 12 */
    uint32_t n_kv_heads;      /* offset 16 */
    uint32_t head_dim;        /* offset 20 */
    uint32_t rotary_dim;      /* offset 24 */
    uint32_t nope_dim;        /* offset 28 */
    uint32_t k_codec;         /* offset 32 */
    uint32_t v_codec;         /* offset 36 */
    uint32_t rope_codec;      /* offset 40 */
    uint32_t rope_layout;     /* offset 44 */
    uint32_t group_size;      /* offset 48 */
    uint32_t flags;           /* offset 52: SPH_GPU_V12C_GQA_* */
    uint32_t shadow_lo;       /* offset 56 */
    uint32_t shadow_hi;       /* offset 60 */
    float    attn_scale;      /* offset 64 */
    uint32_t mask_kind;       /* offset 68: 0=Full, 1=Sliding, 2=Chunk */
    uint32_t window_len;      /* offset 72 */
    uint32_t vr_calib_tokens; /* offset 76: pos >= vr_calib_tokens applies *d_kv_alpha */
} sph_gpu_gqa_comp_params_v12c_t;

SPH_STATIC_ASSERT(sizeof(sph_gpu_gqa_comp_params_v12c_t) == 80U,
                  "sph_gpu_gqa_comp_params_v12c_t must be 80 bytes");

typedef sph_status_t (*sph_gpu_kv_append_encoded_f32_v12c_fn)(
    sph_gpu_device_t*                     dev,
    const sph_gpu_kv_append_params_v12c_t* params,
    const sph_gpu_buffer_t*               ctrl_buf,
    const sph_gpu_buffer_t*               k_post_rope_buf,
    const sph_gpu_buffer_t*               v_in_buf,
    const sph_gpu_buffer_t*               k_prerope_buf,
    sph_gpu_buffer_t*                     k_cache_buf,
    sph_gpu_buffer_t*                     v_cache_buf,
    sph_gpu_buffer_t*                     vr_norms_buf,
    uint64_t                              vr_norms_byte_offset,
    sph_gpu_buffer_t*                     prerope_stage_buf,
    sph_gpu_buffer_t*                     err_buf,
    sph_error_t*                          out_err);

typedef sph_status_t (*sph_gpu_cat0_finalize_blocks_f32_v12c_fn)(
    sph_gpu_device_t*                      dev,
    const sph_gpu_cat0_params_v12c_t*      cat0_params,
    const sph_gpu_kv_append_params_v12c_t* kv_params,
    const sph_gpu_buffer_t*                k_cache_buf,
    const sph_gpu_buffer_t*                k_prerope_buf,
    sph_gpu_buffer_t*                      prerope_stage_buf,
    sph_gpu_buffer_t*                      pole_q8_buf,
    sph_gpu_buffer_t*                      pole_scale_buf,
    sph_gpu_buffer_t*                      err_buf,
    sph_error_t*                           out_err);

typedef sph_status_t (*sph_gpu_cat0_score_select_f32_v12c_fn)(
    sph_gpu_device_t*                 dev,
    const sph_gpu_cat0_params_v12c_t* params,
    uint32_t                          m_queries,
    uint32_t                          q_head_dim,
    uint32_t                          q_slice_offset,
    uint32_t                          q_flags,
    uint32_t                          qpool_limit,
    const sph_gpu_buffer_t*           q_buf,
    const sph_gpu_buffer_t*           pole_q8_buf,
    const sph_gpu_buffer_t*           pole_scale_buf,
    sph_gpu_buffer_t*                 sel_blocks_buf,
    sph_gpu_buffer_t*                 sel_counts_buf,
    sph_gpu_buffer_t*                 telemetry_buf,
    sph_gpu_buffer_t*                 err_buf,
    sph_error_t*                      out_err);

typedef sph_status_t (*sph_gpu_gqa_attn_compressed_f32_v12c_fn)(
    sph_gpu_device_t*                     dev,
    const sph_gpu_gqa_comp_params_v12c_t* params,
    const sph_gpu_buffer_t*               ctrl_buf,
    const sph_gpu_buffer_t*               q_buf,
    const sph_gpu_buffer_t*               k_cache_buf,
    const sph_gpu_buffer_t*               v_cache_buf,
    const sph_gpu_buffer_t*               gate_buf,
    const sph_gpu_buffer_t*               sinks_buf,
    const sph_gpu_buffer_t*               kv_alpha_buf,
    uint64_t                              kv_alpha_byte_offset,
    const sph_gpu_buffer_t*               sel_blocks_buf,
    const sph_gpu_buffer_t*               sel_counts_buf,
    uint32_t                              sparse_group_size,
    uint32_t                              max_selected_blocks,
    sph_gpu_buffer_t*                     att_out_buf,
    sph_gpu_buffer_t*                     err_buf,
    sph_error_t*                          out_err);

typedef struct sph_gpu_ops_v12c {
    uint32_t struct_size;  /* offset  0: == 48U on 64-bit */
    uint32_t version;      /* offset  4: == SPH_GPU_OPS_V12C_ABI_VERSION (1U) */
    uint32_t backend_kind; /* offset  8 */
    uint32_t caps_flags;   /* offset 12 */
    sph_gpu_kv_append_encoded_f32_v12c_fn    kv_append_encoded_f32;    /* offset 16 (64-bit) */
    sph_gpu_cat0_finalize_blocks_f32_v12c_fn cat0_finalize_blocks_f32; /* offset 24 (64-bit) */
    sph_gpu_cat0_score_select_f32_v12c_fn    cat0_score_select_f32;    /* offset 32 (64-bit) */
    sph_gpu_gqa_attn_compressed_f32_v12c_fn  gqa_attn_compressed_f32;  /* offset 40 (64-bit) */
} sph_gpu_ops_v12c_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12c_t, struct_size) == 0U,
                  "sph_gpu_ops_v12c_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12c_t, version) == 4U,
                  "sph_gpu_ops_v12c_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12c_t, kv_append_encoded_f32) == 16U,
                  "sph_gpu_ops_v12c_t.kv_append_encoded_f32 must be at offset 16 on 64-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v12c_t, gqa_attn_compressed_f32) == 40U,
                  "sph_gpu_ops_v12c_t.gqa_attn_compressed_f32 must be at offset 40 on 64-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v12c_t) == 48U,
                  "sph_gpu_ops_v12c_t must be 48 bytes on 64-bit");
#endif

void sph_gpu_ops_v12c_init(sph_gpu_ops_v12c_t* ops);

sph_status_t sph_gpu_get_ops_v12c(
    uint32_t            backend_kind,
    sph_gpu_ops_v12c_t* out_ops,
    sph_error_t*        out_err);

/* ========================================================================== */
/* Phase P4 (`v1.3`): Zero-Bounce MoE VRAM & Async H2D Extension Table (`D-22`)*/
/* ========================================================================== */

#define SPH_GPU_OPS_V13_ABI_VERSION  1U
#define SPH_GPU_V13_MAX_COPY_STREAMS 4U
#define SPH_GPU_V13_MAX_COPY_EVENTS  64U

#define SPH_GPU_V13_CAP_NONE             0U
#define SPH_GPU_V13_CAP_DIRECT_SHARED_4K (1U << 0)
#define SPH_GPU_V13_CAP_PINNED_ASYNC_H2D (1U << 1)

typedef sph_status_t (*sph_gpu_v13_alloc_capsule_pool_4k_fn)(
    sph_gpu_device_t*  dev,
    uint64_t           total_bytes,
    sph_gpu_buffer_t** out_buf,
    void**             out_host_ptr,
    sph_error_t*       out_err);

typedef sph_status_t (*sph_gpu_v13_alloc_pinned_host_4k_fn)(
    sph_gpu_device_t* dev,
    uint64_t          total_bytes,
    void**            out_host_ptr,
    sph_error_t*      out_err);

typedef void (*sph_gpu_v13_free_pinned_host_4k_fn)(
    sph_gpu_device_t* dev,
    void*             host_ptr);

typedef sph_status_t (*sph_gpu_v13_copy_h2d_async_slot_fn)(
    sph_gpu_device_t* dev,
    uint32_t          stream_idx,
    uint32_t          event_slot,
    sph_gpu_buffer_t* dst_buf,
    uint64_t          dst_offset,
    const void*       src_pinned_host,
    uint64_t          nbytes,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_v13_wait_h2d_slot_on_compute_fn)(
    sph_gpu_device_t* dev,
    uint32_t          event_slot,
    sph_error_t*      out_err);

typedef sph_status_t (*sph_gpu_v13_sync_h2d_slot_host_fn)(
    sph_gpu_device_t* dev,
    uint32_t          event_slot,
    sph_error_t*      out_err);

/* Additive P4 (`v1.3`) zero-bounce / async-copy vtable (`64 B` on 64-bit, `40 B` on 32-bit). */
typedef struct sph_gpu_ops_v13 {
    uint32_t                                struct_size;             /* offset  0 */
    uint32_t                                version;                 /* offset  4 */
    uint32_t                                backend_kind;            /* offset  8 */
    uint32_t                                caps_flags;              /* offset 12 */
    sph_gpu_v13_alloc_capsule_pool_4k_fn    alloc_capsule_pool_4k;   /* offset 16 (64-bit) */
    sph_gpu_v13_alloc_pinned_host_4k_fn     alloc_pinned_host_4k;    /* offset 24 (64-bit) */
    sph_gpu_v13_free_pinned_host_4k_fn      free_pinned_host_4k;     /* offset 32 (64-bit) */
    sph_gpu_v13_copy_h2d_async_slot_fn      copy_h2d_async_slot;     /* offset 40 (64-bit) */
    sph_gpu_v13_wait_h2d_slot_on_compute_fn wait_h2d_slot_on_compute;/* offset 48 (64-bit) */
    sph_gpu_v13_sync_h2d_slot_host_fn       sync_h2d_slot_host;      /* offset 56 (64-bit) */
} sph_gpu_ops_v13_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, struct_size) == 0U,
                  "sph_gpu_ops_v13_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, version) == 4U,
                  "sph_gpu_ops_v13_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, alloc_capsule_pool_4k) == 16U,
                  "sph_gpu_ops_v13_t.alloc_capsule_pool_4k must be at offset 16 on 64-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, sync_h2d_slot_host) == 56U,
                  "sph_gpu_ops_v13_t.sync_h2d_slot_host must be at offset 56 on 64-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v13_t) == 64U,
                  "sph_gpu_ops_v13_t must be 64 bytes on 64-bit");
#elif defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT32_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, alloc_capsule_pool_4k) == 16U,
                  "sph_gpu_ops_v13_t.alloc_capsule_pool_4k must be at offset 16 on 32-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v13_t, sync_h2d_slot_host) == 36U,
                  "sph_gpu_ops_v13_t.sync_h2d_slot_host must be at offset 36 on 32-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v13_t) == 40U,
                  "sph_gpu_ops_v13_t must be 40 bytes on 32-bit");
#endif

void sph_gpu_ops_v13_init(sph_gpu_ops_v13_t* ops);

sph_status_t sph_gpu_get_ops_v13(
    uint32_t           backend_kind,
    sph_gpu_ops_v13_t* out_ops,
    sph_error_t*       out_err);

/* ========================================================================== */
/* Phase P5a (`v1.4a`): Additive GPU ASR Kernel Extension Table (`D-23`)      */
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `uint64_t`, `float`,    */
/* pointers; zero `size_t`, `enum`, `bool`, `long`, or hidden padding).       */
/* Frozen `v1.0.1..v1.3` structs above remain byte-for-byte unchanged.        */
/* ========================================================================== */

#define SPH_GPU_OPS_V14_ABI_VERSION  1U

/* Capability flags for `sph_gpu_ops_v14_t.caps_flags` */
#define SPH_GPU_V14_CAP_NONE         0U
#define SPH_GPU_V14_CAP_ASR_OPS      (1U << 0)

/* Unified `v14` activation selector (`D-23 [B-2]`) */
#define SPH_GPU_V14_ACT_NONE         0U
#define SPH_GPU_V14_ACT_GELU_EXACT   1U
#define SPH_GPU_V14_ACT_SILU         2U
#define SPH_GPU_V14_ACT_GLU_SIGMOID  3U
#define SPH_GPU_V14_ACT_RELU         4U

/* `conv1d_f32` mode and weight dtype selectors (`D-23 [B-2]`) */
#define SPH_GPU_V14_CONV1D_DW_SYM    0U /* Depthwise symmetric: [K, C], c_out==c_in, stride==1, odd K, pad==K/2 */
#define SPH_GPU_V14_CONV1D_DENSE     1U /* Dense Conv1d: [K, C_out, C_in] */

#define SPH_GPU_V14_DTYPE_FP32       1U /* IEEE-754 binary32 (matches SPH_DTYPE_FP32) */
#define SPH_GPU_V14_DTYPE_FP16       2U /* IEEE-754 binary16 (matches SPH_DTYPE_FP16) */

/* Fixed-width Conv1d parameters (`40 B`, zero padding under `-Wpadded`) */
typedef struct sph_gpu_conv1d_params_v14 {
    uint32_t conv_kind;   /* offset  0: SPH_GPU_V14_CONV1D_DW_SYM (0U) or DENSE (1U) */
    uint32_t t_in;        /* offset  4: input frame count */
    uint32_t t_out;       /* offset  8: output frame count (must equal (t_in+2*pad-K)/stride+1) */
    uint32_t c_in;        /* offset 12: input channels */
    uint32_t c_out;       /* offset 16: output channels (== c_in for DW_SYM) */
    uint32_t kernel_size; /* offset 20: kernel taps K (>= 1; odd for DW_SYM) */
    uint32_t stride;      /* offset 24: stride (>= 1; == 1 for DW_SYM) */
    uint32_t padding;     /* offset 28: symmetric zero-padding (== K/2 for DW_SYM) */
    uint32_t act_kind;    /* offset 32: SPH_GPU_V14_ACT_{NONE=0, GELU_EXACT=1, SILU=2} */
    uint32_t w_dtype;     /* offset 36: SPH_GPU_V14_DTYPE_{FP32=1, FP16=2} */
} sph_gpu_conv1d_params_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_conv1d_params_v14_t, conv_kind) == 0U,
                  "sph_gpu_conv1d_params_v14_t.conv_kind must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_conv1d_params_v14_t, w_dtype) == 36U,
                  "sph_gpu_conv1d_params_v14_t.w_dtype must be at offset 36");
SPH_STATIC_ASSERT(sizeof(sph_gpu_conv1d_params_v14_t) == 40U,
                  "sph_gpu_conv1d_params_v14_t must be 40 bytes");

/* Fixed-width bidirectional/causal/cross ASR attention parameters (`40 B`, zero padding) */
typedef struct sph_gpu_asr_attn_params_v14 {
    uint32_t m_q;        /* offset  0: query rows */
    uint32_t t_kv;       /* offset  4: key/value rows (> 0 when m_q > 0) */
    uint32_t n_heads;    /* offset  8: query heads (>= 1, divisible by n_kv_heads) */
    uint32_t n_kv_heads; /* offset 12: KV heads (>= 1) */
    uint32_t head_dim;   /* offset 16: head dimension in [1..256] */
    uint32_t causal;     /* offset 20: 0U = bidirectional/cross, 1U = causal */
    uint32_t pos_offset; /* offset 24: query start position (causal: pos_offset + m_q <= t_kv) */
    uint32_t kv_stride;  /* offset 28: K/V row stride in floats (0U -> n_kv_heads * head_dim) */
    float    scale;      /* offset 32: softmax scale (finite; 0.0f -> 1/sqrt(head_dim)) */
    uint32_t reserved0;  /* offset 36: MUST be 0U */
} sph_gpu_asr_attn_params_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_asr_attn_params_v14_t, m_q) == 0U,
                  "sph_gpu_asr_attn_params_v14_t.m_q must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_asr_attn_params_v14_t, reserved0) == 36U,
                  "sph_gpu_asr_attn_params_v14_t.reserved0 must be at offset 36");
SPH_STATIC_ASSERT(sizeof(sph_gpu_asr_attn_params_v14_t) == 40U,
                  "sph_gpu_asr_attn_params_v14_t must be 40 bytes");

/*
 * Two-pass FP32 LayerNorm (`var = mean((x - mu)^2)`): `w_buf` and `b_buf` are nullable
 * (`1.0f` / `0.0f`). Exact in-place (`x_buf == y_buf && x_offset == y_offset`) allowed;
 * partial overlapping alias rejected (`SPH_ERR_INVALID_ARGUMENT`). Offsets 4B-aligned.
 */
typedef sph_status_t (*sph_gpu_v14_layernorm_f32_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* x_buf,
    uint64_t                x_offset,
    const sph_gpu_buffer_t* w_buf,
    uint64_t                w_offset,
    const sph_gpu_buffer_t* b_buf,
    uint64_t                b_offset,
    sph_gpu_buffer_t*       y_buf,
    uint64_t                y_offset,
    uint32_t                m,
    uint32_t                d,
    float                   eps,
    sph_error_t*            out_err);

/*
 * Token-major `[t, c]` FP32 Conv1d (`DW_SYM` or `DENSE`, FP32 or FP16 weights, optional bias,
 * optional fused `NONE`/`GELU_EXACT`/`SILU`). Aliasing `x_buf == y_buf` is forbidden.
 */
typedef sph_status_t (*sph_gpu_v14_conv1d_f32_fn)(
    sph_gpu_device_t*                  dev,
    const sph_gpu_conv1d_params_v14_t* params,
    const sph_gpu_buffer_t*            x_buf,
    uint64_t                           x_offset,
    const sph_gpu_buffer_t*            w_buf,
    uint64_t                           w_offset,
    const sph_gpu_buffer_t*            b_buf,
    uint64_t                           b_offset,
    sph_gpu_buffer_t*                  y_buf,
    uint64_t                           y_offset,
    sph_error_t*                       out_err);

/*
 * Elementwise FP32 activation (`act_kind in {GELU_EXACT=1, SILU=2, GLU_SIGMOID=3, RELU=4}`).
 * For `GLU_SIGMOID`, `d` is output width (`x` `[m, 2*d]` -> `y` `[m, d]`) and `x_buf == y_buf`
 * is strictly forbidden (`SPH_ERR_INVALID_ARGUMENT`). Unary ops permit exact in-place.
 */
typedef sph_status_t (*sph_gpu_v14_act_elemwise_f32_fn)(
    sph_gpu_device_t*       dev,
    const sph_gpu_buffer_t* x_buf,
    uint64_t                x_offset,
    sph_gpu_buffer_t*       y_buf,
    uint64_t                y_offset,
    uint32_t                m,
    uint32_t                d,
    uint32_t                act_kind,
    sph_error_t*            out_err);

/*
 * Read-only FP32 bidirectional/causal/cross multi-head attention (`head_dim <= 256`,
 * exact FP32 `expf` softmax). `q_buf`/`k_buf`/`v_buf` are read-only `const` inputs.
 */
typedef sph_status_t (*sph_gpu_v14_asr_attn_f32_fn)(
    sph_gpu_device_t*                    dev,
    const sph_gpu_asr_attn_params_v14_t* params,
    const sph_gpu_buffer_t*              q_buf,
    uint64_t                             q_offset,
    const sph_gpu_buffer_t*              k_buf,
    uint64_t                             k_offset,
    const sph_gpu_buffer_t*              v_buf,
    uint64_t                             v_offset,
    sph_gpu_buffer_t*                    out_buf,
    uint64_t                             out_offset,
    sph_error_t*                         out_err);

/* Row-broadcast FP32 bias addition: `y[r * ldy + c] += b[c]` (`ldy >= n`, 4B-aligned). */
typedef sph_status_t (*sph_gpu_v14_add_bias_f32_fn)(
    sph_gpu_device_t*       dev,
    sph_gpu_buffer_t*       y_buf,
    uint64_t                y_offset,
    const sph_gpu_buffer_t* b_buf,
    uint64_t                b_offset,
    uint32_t                m,
    uint32_t                n,
    uint32_t                ldy,
    sph_error_t*            out_err);

/* Additive P5a (`v1.4a`) GPU ASR vtable (`56 B` on 64-bit, `36 B` on 32-bit, non-NULL pointers). */
typedef struct sph_gpu_ops_v14 {
    uint32_t                        struct_size;      /* offset  0 */
    uint32_t                        version;          /* offset  4 */
    uint32_t                        backend_kind;     /* offset  8 */
    uint32_t                        caps_flags;       /* offset 12 */
    sph_gpu_v14_layernorm_f32_fn    layernorm_f32;    /* offset 16 */
    sph_gpu_v14_conv1d_f32_fn       conv1d_f32;       /* offset 24 (64-bit) / 20 (32-bit) */
    sph_gpu_v14_act_elemwise_f32_fn act_elemwise_f32; /* offset 32 (64-bit) / 24 (32-bit) */
    sph_gpu_v14_asr_attn_f32_fn     asr_attn_f32;     /* offset 40 (64-bit) / 28 (32-bit) */
    sph_gpu_v14_add_bias_f32_fn     add_bias_f32;     /* offset 48 (64-bit) / 32 (32-bit) */
} sph_gpu_ops_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, struct_size) == 0U,
                  "sph_gpu_ops_v14_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, version) == 4U,
                  "sph_gpu_ops_v14_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, backend_kind) == 8U,
                  "sph_gpu_ops_v14_t.backend_kind must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, caps_flags) == 12U,
                  "sph_gpu_ops_v14_t.caps_flags must be at offset 12");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, layernorm_f32) == 16U,
                  "sph_gpu_ops_v14_t.layernorm_f32 must be at offset 16 on 64-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, add_bias_f32) == 48U,
                  "sph_gpu_ops_v14_t.add_bias_f32 must be at offset 48 on 64-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v14_t) == 56U,
                  "sph_gpu_ops_v14_t must be 56 bytes on 64-bit");
#elif defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT32_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, layernorm_f32) == 16U,
                  "sph_gpu_ops_v14_t.layernorm_f32 must be at offset 16 on 32-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v14_t, add_bias_f32) == 32U,
                  "sph_gpu_ops_v14_t.add_bias_f32 must be at offset 32 on 32-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v14_t) == 36U,
                  "sph_gpu_ops_v14_t must be 36 bytes on 32-bit");
#endif

void sph_gpu_ops_v14_init(sph_gpu_ops_v14_t* ops);

sph_status_t sph_gpu_get_ops_v14(
    uint32_t           backend_kind,
    sph_gpu_ops_v14_t* out_ops,
    sph_error_t*       out_err);

/* ========================================================================== */
/* Phase P5b (`v1.4b`): Additive GPU First-Mile Kernel Extension (`D-24`)     */
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `uint64_t`, `float`,    */
/* pointers; zero `size_t`, `enum`, `bool`, `long`, or hidden padding under   */
/* `-Wpadded`). Frozen `v1.0.1..v1.4a` structs above remain untouched.        */
/* ========================================================================== */

#define SPH_GPU_OPS_V15_ABI_VERSION          1U

#define SPH_GPU_V15_CAP_NONE                 0U
#define SPH_GPU_V15_CAP_FIRST_MILE_OPS       (1U << 0)

/* Unified `v15` activation enum (exact superset of `v14` 0..4, zero collision) */
#define SPH_GPU_V15_ACT_NONE                 0U
#define SPH_GPU_V15_ACT_GELU_EXACT           1U
#define SPH_GPU_V15_ACT_SILU                 2U
#define SPH_GPU_V15_ACT_GLU_SIGMOID          3U /* Banned in conv1d_ex/conv2d/group_norm/elemwise_ex */
#define SPH_GPU_V15_ACT_RELU                 4U
#define SPH_GPU_V15_ACT_LEAKY_RELU           5U /* act_param = alpha */
#define SPH_GPU_V15_ACT_PRELU_SCALAR         6U /* act_param = scalar slope */
#define SPH_GPU_V15_ACT_GELU_TANH            7U /* 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))) */
#define SPH_GPU_V15_ACT_SIGMOID              8U
#define SPH_GPU_V15_ACT_TANH                 9U
#define SPH_GPU_V15_ACT_ABS                  10U

#define SPH_GPU_V15_DTYPE_FP32               1U
#define SPH_GPU_V15_DTYPE_FP16               2U

#define SPH_GPU_V15_NORM_GROUP               0U /* GroupNorm(G, C) over [N, C, S]; G=1 GlobLN, G=C InstanceNorm */
#define SPH_GPU_V15_NORM_CHANNEL_FIRST_LN    1U /* LayerNorm over C at each s in [N, C, S] (ReDimNet2 / TIGER LN4D) */
#define SPH_GPU_V15_NORM_BATCHNORM_AFFINE    2U /* Pre-folded eval BatchNorm: y = x * w[c] + b[c] */

#define SPH_GPU_V15_POOL_MAX1D               0U
#define SPH_GPU_V15_POOL_ADAPTIVE_AVG1D      1U
#define SPH_GPU_V15_INTERP_NEAREST1D         2U

#define SPH_GPU_V15_ELEM_ACT                 0U /* y = act(a, param0) */
#define SPH_GPU_V15_ELEM_ADD                 1U /* y = a + b */
#define SPH_GPU_V15_ELEM_MUL_ADD             2U /* y = a * b + c */
#define SPH_GPU_V15_ELEM_SOFTMAX_ROWS        3U /* [dim0=rows, dim1=cols], flags&1 -> log_softmax */
#define SPH_GPU_V15_ELEM_PERMUTE_4D          4U /* [dim0..dim3], perm_packed = p0|(p1<<8)|(p2<<16)|(p3<<24) */
#define SPH_GPU_V15_ELEM_TIGER_MASK_APPLY    5U /* GLU-sigmoid + complex mask apply (flags&1==0: sum-to-unity) */

/* Channel-first [N, C_in, L_in] -> [N, C_out, L_out] Conv1d (`56 B`, 0 padding) */
typedef struct sph_gpu_conv1d_ex_params_v15 {
    uint32_t batch;       /* offset  0 */
    uint32_t c_in;        /* offset  4 */
    uint32_t c_out;       /* offset  8 */
    uint32_t l_in;        /* offset 12 */
    uint32_t l_out;       /* offset 16 */
    uint32_t kernel_size; /* offset 20 */
    uint32_t stride;      /* offset 24 */
    uint32_t padding;     /* offset 28 */
    uint32_t dilation;    /* offset 32 */
    uint32_t groups;      /* offset 36 */
    uint32_t act_kind;    /* offset 40 */
    uint32_t w_dtype;     /* offset 44 */
    float    act_param;   /* offset 48 */
    uint32_t reserved0;   /* offset 52: MUST be 0U */
} sph_gpu_conv1d_ex_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_conv1d_ex_params_v15_t, batch) == 0U,
                  "sph_gpu_conv1d_ex_params_v15_t.batch must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_conv1d_ex_params_v15_t, reserved0) == 52U,
                  "sph_gpu_conv1d_ex_params_v15_t.reserved0 must be at offset 52");
SPH_STATIC_ASSERT(sizeof(sph_gpu_conv1d_ex_params_v15_t) == 56U,
                  "sph_gpu_conv1d_ex_params_v15_t must be 56 bytes");

/* Channel-first [N, C_in, H_in, W_in] -> [N, C_out, H_out, W_out] Conv2d (`80 B`, 0 padding) */
typedef struct sph_gpu_conv2d_params_v15 {
    uint32_t batch;       /* offset  0 */
    uint32_t c_in;        /* offset  4 */
    uint32_t c_out;       /* offset  8 */
    uint32_t h_in;        /* offset 12 */
    uint32_t w_in;        /* offset 16 */
    uint32_t h_out;       /* offset 20 */
    uint32_t w_out;       /* offset 24 */
    uint32_t k_h;         /* offset 28 */
    uint32_t k_w;         /* offset 32 */
    uint32_t stride_h;    /* offset 36 */
    uint32_t stride_w;    /* offset 40 */
    uint32_t pad_h;       /* offset 44 */
    uint32_t pad_w;       /* offset 48 */
    uint32_t dil_h;       /* offset 52 */
    uint32_t dil_w;       /* offset 56 */
    uint32_t groups;      /* offset 60 */
    uint32_t act_kind;    /* offset 64 */
    uint32_t w_dtype;     /* offset 68 */
    float    act_param;   /* offset 72 */
    uint32_t reserved0;   /* offset 76: MUST be 0U */
} sph_gpu_conv2d_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_conv2d_params_v15_t, batch) == 0U,
                  "sph_gpu_conv2d_params_v15_t.batch must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_conv2d_params_v15_t, reserved0) == 76U,
                  "sph_gpu_conv2d_params_v15_t.reserved0 must be at offset 76");
SPH_STATIC_ASSERT(sizeof(sph_gpu_conv2d_params_v15_t) == 80U,
                  "sph_gpu_conv2d_params_v15_t must be 80 bytes");

/* Channel-first two-pass FP32 GroupNorm / InstanceNorm / ChannelFirstLN / BN-affine (`40 B`, 0 padding) */
typedef struct sph_gpu_group_norm_params_v15 {
    uint32_t norm_mode;         /* offset  0 */
    uint32_t batch;             /* offset  4 */
    uint32_t channels;          /* offset  8 */
    uint32_t spatial_size;      /* offset 12 */
    uint32_t num_groups;        /* offset 16 */
    uint32_t valid_spatial_len; /* offset 20: 0U = spatial_size, or 1..spatial_size (tail zeroed!) */
    uint32_t act_kind;          /* offset 24 */
    float    eps;               /* offset 28 */
    float    act_param;         /* offset 32 */
    uint32_t reserved0;         /* offset 36: MUST be 0U */
} sph_gpu_group_norm_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_group_norm_params_v15_t, norm_mode) == 0U,
                  "sph_gpu_group_norm_params_v15_t.norm_mode must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_group_norm_params_v15_t, reserved0) == 36U,
                  "sph_gpu_group_norm_params_v15_t.reserved0 must be at offset 36");
SPH_STATIC_ASSERT(sizeof(sph_gpu_group_norm_params_v15_t) == 40U,
                  "sph_gpu_group_norm_params_v15_t must be 40 bytes");

/* Channel-first 1D MaxPool / AdaptiveAvgPool / Nearest-Neighbor Interpolate (`40 B`, 0 padding) */
typedef struct sph_gpu_pool_interp_1d_params_v15 {
    uint32_t mode;        /* offset  0 */
    uint32_t batch;       /* offset  4 */
    uint32_t channels;    /* offset  8 */
    uint32_t l_in;        /* offset 12 */
    uint32_t l_out;       /* offset 16 */
    uint32_t kernel_size; /* offset 20 */
    uint32_t stride;      /* offset 24 */
    uint32_t padding;     /* offset 28 */
    uint32_t reserved0;   /* offset 32: MUST be 0U */
    uint32_t reserved1;   /* offset 36: MUST be 0U */
} sph_gpu_pool_interp_1d_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_pool_interp_1d_params_v15_t, mode) == 0U,
                  "sph_gpu_pool_interp_1d_params_v15_t.mode must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_pool_interp_1d_params_v15_t, reserved1) == 36U,
                  "sph_gpu_pool_interp_1d_params_v15_t.reserved1 must be at offset 36");
SPH_STATIC_ASSERT(sizeof(sph_gpu_pool_interp_1d_params_v15_t) == 40U,
                  "sph_gpu_pool_interp_1d_params_v15_t must be 40 bytes");

/* Unidirectional/Bidirectional IFGO FP32 LSTM layer (`32 B`, 0 padding) */
typedef struct sph_gpu_bilstm_params_v15 {
    uint32_t batch;           /* offset  0 */
    uint32_t t_max;           /* offset  4 */
    uint32_t input_size;      /* offset  8 */
    uint32_t hidden_size;     /* offset 12: [1..1024] */
    uint32_t directions;      /* offset 16: 1U or 2U */
    uint32_t w_dtype;         /* offset 20: FP32 (1U) or FP16 (2U) */
    uint32_t has_lengths_buf; /* offset 24: 0U or 1U */
    uint32_t reserved0;       /* offset 28: MUST be 0U */
} sph_gpu_bilstm_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_bilstm_params_v15_t, batch) == 0U,
                  "sph_gpu_bilstm_params_v15_t.batch must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_bilstm_params_v15_t, reserved0) == 28U,
                  "sph_gpu_bilstm_params_v15_t.reserved0 must be at offset 28");
SPH_STATIC_ASSERT(sizeof(sph_gpu_bilstm_params_v15_t) == 32U,
                  "sph_gpu_bilstm_params_v15_t must be 32 bytes");

/* Attentive Statistics Pooling (`ReDimNet2+`, `32 B`, 0 padding) */
typedef struct sph_gpu_astp_params_v15 {
    uint32_t batch;              /* offset  0 */
    uint32_t channels;           /* offset  4 */
    uint32_t t_max;              /* offset  8 */
    uint32_t bottleneck;         /* offset 12 */
    uint32_t global_context_att; /* offset 16: 0U or 1U */
    uint32_t w_dtype;            /* offset 20: FP32 (1U) or FP16 (2U) */
    float    eps;                /* offset 24: finite > 0.0f */
    uint32_t has_lengths_buf;    /* offset 28: 0U or 1U */
} sph_gpu_astp_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_astp_params_v15_t, batch) == 0U,
                  "sph_gpu_astp_params_v15_t.batch must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_astp_params_v15_t, has_lengths_buf) == 28U,
                  "sph_gpu_astp_params_v15_t.has_lengths_buf must be at offset 28");
SPH_STATIC_ASSERT(sizeof(sph_gpu_astp_params_v15_t) == 32U,
                  "sph_gpu_astp_params_v15_t must be 32 bytes");

/* Strided Batched FP32 GEMM (`72 B`, 0 padding, uint64_t strides) */
typedef struct sph_gpu_bgemm_params_v15 {
    uint32_t batch;     /* offset  0 */
    uint32_t m;         /* offset  4 */
    uint32_t n;         /* offset  8 */
    uint32_t k;         /* offset 12 */
    uint32_t trans_a;   /* offset 16 */
    uint32_t trans_b;   /* offset 20 */
    uint32_t lda;       /* offset 24 */
    uint32_t ldb;       /* offset 28 */
    uint32_t ldc;       /* offset 32 */
    uint32_t reserved0; /* offset 36: MUST be 0U */
    float    alpha;     /* offset 40 */
    float    beta;      /* offset 44 */
    uint64_t stride_a;  /* offset 48 (in floats) */
    uint64_t stride_b;  /* offset 56 (in floats) */
    uint64_t stride_c;  /* offset 64 (in floats) */
} sph_gpu_bgemm_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_bgemm_params_v15_t, batch) == 0U,
                  "sph_gpu_bgemm_params_v15_t.batch must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_bgemm_params_v15_t, stride_a) == 48U,
                  "sph_gpu_bgemm_params_v15_t.stride_a must be at offset 48");
SPH_STATIC_ASSERT(offsetof(sph_gpu_bgemm_params_v15_t, stride_c) == 64U,
                  "sph_gpu_bgemm_params_v15_t.stride_c must be at offset 64");
SPH_STATIC_ASSERT(sizeof(sph_gpu_bgemm_params_v15_t) == 72U,
                  "sph_gpu_bgemm_params_v15_t must be 72 bytes");

/* Extended elementwise / softmax / 4D permute / TIGER complex mask (`48 B`, 0 padding) */
typedef struct sph_gpu_elemwise_ex_params_v15 {
    uint32_t op_kind;     /* offset  0 */
    uint32_t act_kind;    /* offset  4 */
    uint32_t dim0;        /* offset  8 */
    uint32_t dim1;        /* offset 12 */
    uint32_t dim2;        /* offset 16 */
    uint32_t dim3;        /* offset 20 */
    uint32_t perm_packed; /* offset 24 */
    uint32_t flags;       /* offset 28 */
    float    param0;      /* offset 32 */
    float    param1;      /* offset 36 */
    uint32_t reserved0;   /* offset 40: MUST be 0U */
    uint32_t reserved1;   /* offset 44: MUST be 0U */
} sph_gpu_elemwise_ex_params_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_elemwise_ex_params_v15_t, op_kind) == 0U,
                  "sph_gpu_elemwise_ex_params_v15_t.op_kind must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_elemwise_ex_params_v15_t, reserved1) == 44U,
                  "sph_gpu_elemwise_ex_params_v15_t.reserved1 must be at offset 44");
SPH_STATIC_ASSERT(sizeof(sph_gpu_elemwise_ex_params_v15_t) == 48U,
                  "sph_gpu_elemwise_ex_params_v15_t must be 48 bytes");

/* Function pointer contracts (all byte offsets 4B-aligned; aliasing banned where noted) */
typedef sph_status_t (*sph_gpu_v15_conv1d_ex_f32_fn)(
    sph_gpu_device_t*                     dev,
    const sph_gpu_conv1d_ex_params_v15_t* params,
    const sph_gpu_buffer_t*               x_buf, uint64_t x_offset,
    const sph_gpu_buffer_t*               w_buf, uint64_t w_offset,
    const sph_gpu_buffer_t*               b_buf, uint64_t b_offset, /* nullable */
    sph_gpu_buffer_t*                     y_buf, uint64_t y_offset, /* x_buf != y_buf */
    sph_error_t*                          out_err);

typedef sph_status_t (*sph_gpu_v15_conv2d_f32_fn)(
    sph_gpu_device_t*                  dev,
    const sph_gpu_conv2d_params_v15_t* params,
    const sph_gpu_buffer_t*            x_buf, uint64_t x_offset,
    const sph_gpu_buffer_t*            w_buf, uint64_t w_offset,
    const sph_gpu_buffer_t*            b_buf, uint64_t b_offset, /* nullable */
    sph_gpu_buffer_t*                  y_buf, uint64_t y_offset, /* x_buf != y_buf */
    sph_error_t*                       out_err);

typedef sph_status_t (*sph_gpu_v15_group_norm_f32_fn)(
    sph_gpu_device_t*                      dev,
    const sph_gpu_group_norm_params_v15_t* params,
    const sph_gpu_buffer_t*                x_buf, uint64_t x_offset,
    const sph_gpu_buffer_t*                w_buf, uint64_t w_offset, /* nullable */
    const sph_gpu_buffer_t*                b_buf, uint64_t b_offset, /* nullable */
    sph_gpu_buffer_t*                      y_buf, uint64_t y_offset, /* exact in-place ok */
    sph_error_t*                           out_err);

typedef sph_status_t (*sph_gpu_v15_pool_interp_1d_f32_fn)(
    sph_gpu_device_t*                          dev,
    const sph_gpu_pool_interp_1d_params_v15_t* params,
    const sph_gpu_buffer_t*                    x_buf, uint64_t x_offset,
    sph_gpu_buffer_t*                          y_buf, uint64_t y_offset, /* x_buf != y_buf */
    sph_error_t*                               out_err);

typedef sph_status_t (*sph_gpu_v15_bilstm_layer_f32_fn)(
    sph_gpu_device_t*                  dev,
    const sph_gpu_bilstm_params_v15_t* params,
    const sph_gpu_buffer_t*            x_buf,       uint64_t x_offset,
    const sph_gpu_buffer_t*            w_ih_buf,    uint64_t w_ih_offset,
    const sph_gpu_buffer_t*            w_hh_buf,    uint64_t w_hh_offset,
    const sph_gpu_buffer_t*            b_buf,       uint64_t b_offset,    /* nullable: pre-summed b_ih+b_hh */
    const sph_gpu_buffer_t*            lengths_buf, uint64_t lengths_off, /* nullable */
    sph_gpu_buffer_t*                  scratch_buf, uint64_t scratch_off, /* disjoint */
    sph_gpu_buffer_t*                  y_buf,       uint64_t y_offset,    /* disjoint */
    sph_error_t*                       out_err);

typedef sph_status_t (*sph_gpu_v15_astp_pool_f32_fn)(
    sph_gpu_device_t*                dev,
    const sph_gpu_astp_params_v15_t* params,
    const sph_gpu_buffer_t*          x_buf,       uint64_t x_offset,
    const sph_gpu_buffer_t*          w1_buf,      uint64_t w1_offset,
    const sph_gpu_buffer_t*          b1_buf,      uint64_t b1_offset,   /* nullable */
    const sph_gpu_buffer_t*          w2_buf,      uint64_t w2_offset,
    const sph_gpu_buffer_t*          b2_buf,      uint64_t b2_offset,   /* nullable */
    const sph_gpu_buffer_t*          lengths_buf, uint64_t lengths_off, /* nullable */
    sph_gpu_buffer_t*                scratch_buf, uint64_t scratch_off, /* disjoint */
    sph_gpu_buffer_t*                y_buf,       uint64_t y_offset,    /* disjoint */
    sph_error_t*                     out_err);

typedef sph_status_t (*sph_gpu_v15_batched_gemm_f32_fn)(
    sph_gpu_device_t*                 dev,
    const sph_gpu_bgemm_params_v15_t* params,
    const sph_gpu_buffer_t*           a_buf, uint64_t a_offset,
    const sph_gpu_buffer_t*           b_buf, uint64_t b_offset,
    sph_gpu_buffer_t*                 c_buf, uint64_t c_offset, /* c_buf != a_buf && c_buf != b_buf */
    sph_error_t*                      out_err);

typedef sph_status_t (*sph_gpu_v15_elemwise_ex_f32_fn)(
    sph_gpu_device_t*                       dev,
    const sph_gpu_elemwise_ex_params_v15_t* params,
    const sph_gpu_buffer_t*                 a_buf, uint64_t a_offset,
    const sph_gpu_buffer_t*                 b_buf, uint64_t b_offset, /* nullable */
    const sph_gpu_buffer_t*                 c_buf, uint64_t c_offset, /* nullable */
    sph_gpu_buffer_t*                       y_buf, uint64_t y_offset,
    sph_error_t*                            out_err);

/* Additive P5b (`v1.4b`) GPU First-Mile vtable (`80 B` on 64-bit, `48 B` on 32-bit, non-NULL pointers) */
typedef struct sph_gpu_ops_v15 {
    uint32_t                          struct_size;       /* offset  0 */
    uint32_t                          version;           /* offset  4 */
    uint32_t                          backend_kind;      /* offset  8 */
    uint32_t                          caps_flags;        /* offset 12 */
    sph_gpu_v15_conv1d_ex_f32_fn      conv1d_ex_f32;     /* offset 16 */
    sph_gpu_v15_conv2d_f32_fn         conv2d_f32;        /* offset 24 (64-bit) / 20 (32-bit) */
    sph_gpu_v15_group_norm_f32_fn     group_norm_f32;    /* offset 32 (64-bit) / 24 (32-bit) */
    sph_gpu_v15_pool_interp_1d_f32_fn pool_interp_1d_f32;/* offset 40 (64-bit) / 28 (32-bit) */
    sph_gpu_v15_bilstm_layer_f32_fn   bilstm_layer_f32;  /* offset 48 (64-bit) / 32 (32-bit) */
    sph_gpu_v15_astp_pool_f32_fn      astp_pool_f32;     /* offset 56 (64-bit) / 36 (32-bit) */
    sph_gpu_v15_batched_gemm_f32_fn   batched_gemm_f32;  /* offset 64 (64-bit) / 40 (32-bit) */
    sph_gpu_v15_elemwise_ex_f32_fn    elemwise_ex_f32;   /* offset 72 (64-bit) / 44 (32-bit) */
} sph_gpu_ops_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, struct_size) == 0U,
                  "sph_gpu_ops_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, version) == 4U,
                  "sph_gpu_ops_v15_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, backend_kind) == 8U,
                  "sph_gpu_ops_v15_t.backend_kind must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, caps_flags) == 12U,
                  "sph_gpu_ops_v15_t.caps_flags must be at offset 12");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, conv1d_ex_f32) == 16U,
                  "sph_gpu_ops_v15_t.conv1d_ex_f32 must be at offset 16 on 64-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, elemwise_ex_f32) == 72U,
                  "sph_gpu_ops_v15_t.elemwise_ex_f32 must be at offset 72 on 64-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v15_t) == 80U,
                  "sph_gpu_ops_v15_t must be 80 bytes on 64-bit");
#elif defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT32_MAX)
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, conv1d_ex_f32) == 16U,
                  "sph_gpu_ops_v15_t.conv1d_ex_f32 must be at offset 16 on 32-bit");
SPH_STATIC_ASSERT(offsetof(sph_gpu_ops_v15_t, elemwise_ex_f32) == 44U,
                  "sph_gpu_ops_v15_t.elemwise_ex_f32 must be at offset 44 on 32-bit");
SPH_STATIC_ASSERT(sizeof(sph_gpu_ops_v15_t) == 48U,
                  "sph_gpu_ops_v15_t must be 48 bytes on 32-bit");
#endif

void sph_gpu_ops_v15_init(sph_gpu_ops_v15_t* ops);

sph_status_t sph_gpu_get_ops_v15(
    uint32_t           backend_kind,
    sph_gpu_ops_v15_t* out_ops,
    sph_error_t*       out_err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_GPU_H */
