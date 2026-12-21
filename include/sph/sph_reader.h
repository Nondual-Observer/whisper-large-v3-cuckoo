/*
 * include/sph/sph_reader.h — Pure C11 Container Reader & Scalar Judge ABI (Step A2)
 * =================================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Normative invariants enforced by this header (D-01, D-02, D-04, D-13, D-14):
 *   - Pure C11 ABI (clean under -std=c11 and -std=c++17 -Wall -Wextra -Werror -Wpedantic)
 *   - Every public input/info struct begins with `uint32_t struct_size; uint32_t version;`
 *   - Opaque reader handle (`sph_reader_t`), UTF-8 paths only (no C++, no wchar_t)
 *   - Zero global or thread_local error state; diagnostics use caller stack `sph_error_t`
 */

#ifndef SPH_READER_H
#define SPH_READER_H

#include "sph/sph_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_READER_ABI_VERSION 1U

/* -------------------------------------------------------------------------- */
/* Container Format Kind and Reader Open Flags                                */
/* -------------------------------------------------------------------------- */

typedef enum sph_container_kind {
    SPH_CONTAINER_UNKNOWN        = 0,
    SPH_CONTAINER_UNIFIED        = 1, /* "SPHUNIF\0" v1.x */
    SPH_CONTAINER_LEGACY_V30     = 2, /* "SPH3V30\0" v3 16-byte header */
    SPH_CONTAINER_LEGACY_4CPU    = 3, /* "SPH4CPU\0" v4 16-byte header */
    SPH_CONTAINER_LEGACY_SPH4F64 = 4  /* "SPH4F64\0" v4 16-byte header (D-18) */
} sph_container_kind_t;

#define SPH_OPEN_FLAG_NONE                 ((uint64_t)0ULL)
/* Defer SPH_SEC_TENSOR_DATA digest & payload scale/sign element scan on open */
#define SPH_OPEN_FLAG_LAZY_TENSOR_DIGEST   ((uint64_t)1ULL << 0)
/* D-13 / NEG-21 strict audit: scan all inter-section & inter-storage pad gaps for 0x00 */
#define SPH_OPEN_FLAG_STRICT_ZERO_PADDING  ((uint64_t)1ULL << 1)
#define SPH_OPEN_FLAG_KNOWN_MASK_A2        (SPH_OPEN_FLAG_LAZY_TENSOR_DIGEST | \
                                            SPH_OPEN_FLAG_STRICT_ZERO_PADDING)

/* Opaque immutable container reader handle */
typedef struct sph_reader sph_reader_t;

/* -------------------------------------------------------------------------- */
/* Versioned ABI Input & Info Structs (`struct_size` + `version` first)       */
/* -------------------------------------------------------------------------- */

typedef struct sph_reader_open_options {
    uint32_t struct_size; /* Initialize to sizeof(sph_reader_open_options_t) */
    uint32_t version;     /* Initialize to SPH_READER_ABI_VERSION (1) */
    uint64_t flags;       /* SPH_OPEN_FLAG_* bitmask */
} sph_reader_open_options_t;

SPH_STATIC_ASSERT(offsetof(sph_reader_open_options_t, struct_size) == 0U,
                  "sph_reader_open_options_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_reader_open_options_t, version) == 4U,
                  "sph_reader_open_options_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_reader_open_options_t, flags) == 8U,
                  "sph_reader_open_options_t.flags must be at offset 8");
SPH_STATIC_ASSERT(sizeof(sph_reader_open_options_t) == 16U,
                  "sph_reader_open_options_t must be 16 bytes");

typedef struct sph_container_info {
    uint32_t    struct_size;       /* Initialize to sizeof(sph_container_info_t) */
    uint32_t    version;           /* Initialize to SPH_READER_ABI_VERSION (1) */
    uint32_t    container_kind;    /* sph_container_kind_t */
    uint16_t    format_major;      /* 1 (Unified), 3 (SPH3V30), 4 (SPH4CPU) */
    uint16_t    format_minor;      /* 0 for legacy, minor_version for Unified */
    uint64_t    file_size;         /* Validated physical container size in bytes */
    uint64_t    required_features; /* SPH_REQ_FEAT_* (0 for legacy) */
    uint64_t    optional_features; /* SPH_OPT_FEAT_* (0 for legacy) */
    uint32_t    shard_index;       /* 0-based shard index (0 for legacy) */
    uint32_t    shard_count;       /* Total shards >= 1 (1 for legacy) */
    uint32_t    section_count;     /* Directory section count (0 for legacy) */
    uint32_t    storage_count;     /* storage_objects count */
    uint32_t    tensor_count;      /* Logical tensor views / legacy tensors count */
    uint32_t    codebook_count;    /* Codebooks count */
    uint32_t    transform_count;   /* Orthogonal transforms count */
    uint32_t    reserved0;         /* Zeroed by callee */
    uint8_t     model_uuid[16];    /* Logical package UUID (zeroed for legacy) */
    uint8_t     file_uuid[16];     /* Physical shard UUID (zeroed for legacy) */
    const char* arch_id;           /* NUL-terminated UTF-8 string owned by reader */
    const char* package_name;      /* NUL-terminated UTF-8 string owned by reader */
} sph_container_info_t;

SPH_STATIC_ASSERT(offsetof(sph_container_info_t, struct_size) == 0U,
                  "sph_container_info_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_container_info_t, version) == 4U,
                  "sph_container_info_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_container_info_t, file_size) == 16U,
                  "sph_container_info_t.file_size must be at offset 16");
SPH_STATIC_ASSERT(offsetof(sph_container_info_t, model_uuid) == 72U,
                  "sph_container_info_t.model_uuid must be at offset 72");
SPH_STATIC_ASSERT(offsetof(sph_container_info_t, arch_id) == 104U,
                  "sph_container_info_t.arch_id must be at offset 104");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_container_info_t, package_name) == 112U,
                  "sph_container_info_t.package_name must be at offset 112 on 64-bit targets");
SPH_STATIC_ASSERT(sizeof(sph_container_info_t) == 120U,
                  "sph_container_info_t must be 120 bytes on 64-bit targets");
#endif

typedef struct sph_tensor_info {
    uint32_t    struct_size;       /* Initialize to sizeof(sph_tensor_info_t) */
    uint32_t    version;           /* Initialize to SPH_READER_ABI_VERSION (1) */
    uint32_t    tensor_id;         /* 0 .. tensor_count - 1 */
    uint32_t    storage_id;        /* Backing storage_object ID (0 for legacy) */
    uint32_t    logical_dtype;     /* sph_dtype_t */
    uint32_t    codec_id;          /* sph_codec_t */
    uint32_t    rank;              /* 0 .. SPH_MAX_TENSOR_RANK_V1 (8) */
    uint32_t    executable;        /* 1 if operator-addressable, 0 if backing/aux */
    uint32_t    transform_id;      /* 0 if none, >= 1 transform entry ID */
    uint32_t    transform_alg;     /* sph_transform_alg_t */
    uint32_t    transform_dim;     /* Transform block size (e.g. 64; 0 if none) */
    uint32_t    transform_axis;    /* Logical transform axis (0 if none) */
    uint32_t    transform_state;   /* sph_transform_state_t (NONE / BAKED / RUNTIME) */
    uint32_t    scale_tensor_id;   /* Scale view ID (UINT32_MAX if none / legacy) */
    uint32_t    codebook_id;       /* Codebook ID (UINT32_MAX if none) */
    uint32_t    legacy_transposed; /* 1 if physical storage is [C, R] transposed */
    uint64_t    byte_offset;       /* Byte offset in storage_object (or payload base) */
    uint64_t    nbytes;            /* Primary stored byte span */
    uint64_t    element_count;     /* Product of logical shape[0..rank-1] (1 if rank==0) */
    uint64_t    shape[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    strides[SPH_MAX_TENSOR_RANK_V1];
    uint64_t    block_shape[SPH_MAX_TENSOR_RANK_V1];
    const char* name;              /* NUL-terminated UTF-8 tensor name owned by reader */
} sph_tensor_info_t;

SPH_STATIC_ASSERT(offsetof(sph_tensor_info_t, struct_size) == 0U,
                  "sph_tensor_info_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_tensor_info_t, version) == 4U,
                  "sph_tensor_info_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_tensor_info_t, byte_offset) == 64U,
                  "sph_tensor_info_t.byte_offset must be at offset 64");
SPH_STATIC_ASSERT(offsetof(sph_tensor_info_t, shape) == 88U,
                  "sph_tensor_info_t.shape must be at offset 88");
SPH_STATIC_ASSERT(offsetof(sph_tensor_info_t, name) == 280U,
                  "sph_tensor_info_t.name must be at offset 280");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_tensor_info_t) == 288U,
                  "sph_tensor_info_t must be 288 bytes on 64-bit targets");
#endif

/* -------------------------------------------------------------------------- */
/* Struct Initialization Helpers                                              */
/* -------------------------------------------------------------------------- */

void sph_error_init(sph_error_t* err);
void sph_reader_open_options_init(sph_reader_open_options_t* opts);
void sph_container_info_init(sph_container_info_t* info);
void sph_tensor_info_init(sph_tensor_info_t* info);

/* -------------------------------------------------------------------------- */
/* Container Open, Query, Digest Verification, and Close API                  */
/* -------------------------------------------------------------------------- */

sph_status_t sph_reader_open_file(
    const char*                      utf8_path,
    const sph_reader_open_options_t* opts,
    sph_reader_t**                   out_reader,
    sph_error_t*                     out_err);

/* Caller must keep [data, data + size) alive until sph_reader_close(). */
sph_status_t sph_reader_open_memory(
    const void*                      data,
    size_t                           size,
    const sph_reader_open_options_t* opts,
    sph_reader_t**                   out_reader,
    sph_error_t*                     out_err);

void sph_reader_close(sph_reader_t* reader);

sph_status_t sph_reader_get_container_info(
    const sph_reader_t*   reader,
    sph_container_info_t* out_info,
    sph_error_t*          out_err);

sph_status_t sph_reader_get_section_entry(
    const sph_reader_t*  reader,
    uint32_t             section_index,
    sph_section_entry_t* out_entry,
    sph_error_t*         out_err);

/*
 * Explicitly verifies section payload digest (BLAKE3-256, XXH3-64, or lazy SHA-256
 * per D-14). On SPH_SEC_TENSOR_DATA opened with SPH_OPEN_FLAG_LAZY_TENSOR_DIGEST,
 * also verifies scale and RHT sign tensor payload invariants.
 */
sph_status_t sph_reader_verify_section_digest(
    const sph_reader_t* reader,
    uint32_t            section_index,
    sph_error_t*        out_err);

sph_status_t sph_reader_get_tensor_info(
    const sph_reader_t* reader,
    uint32_t            tensor_id,
    sph_tensor_info_t*  out_info,
    sph_error_t*        out_err);

sph_status_t sph_reader_find_tensor(
    const sph_reader_t* reader,
    const char*         utf8_name,
    uint32_t*           out_tensor_id,
    sph_error_t*        out_err);

/* -------------------------------------------------------------------------- */
/* Scalar Reference Judge Materialization API (0 Heap Allocs, 0 ULP)          */
/* -------------------------------------------------------------------------- */

/*
 * Materializes logical tensor `tensor_id` into canonical row-major binary32 floats.
 *   - If transform_state == SPH_TRANSFORM_STATE_BAKED: does NOT re-apply transform.
 *   - If transform_state == SPH_TRANSFORM_STATE_RUNTIME: applies exact inverse
 *     transform along logical `transform_axis` slices addressed via `(shape, strides)`.
 */
sph_status_t sph_reader_decode_tensor_f32(
    const sph_reader_t* reader,
    uint32_t            tensor_id,
    float*              out_f32,
    size_t              out_elem_capacity,
    sph_error_t*        out_err);

/*
 * Materializes dequantized logical elements prior to any RUNTIME transform
 * (for SPH4CPU `q_axis == "out"`, includes physical `[C, R] -> [R, C]` transpose).
 */
sph_status_t sph_reader_decode_tensor_pretransform_f32(
    const sph_reader_t* reader,
    uint32_t            tensor_id,
    float*              out_f32,
    size_t              out_elem_capacity,
    sph_error_t*        out_err);

/*
 * Copies a `SPH_CODEC_RAW` tensor (including exact integer/bool tensors and assets)
 * into contiguous canonical row-major logical element bytes.
 */
sph_status_t sph_reader_read_tensor_raw(
    const sph_reader_t* reader,
    uint32_t            tensor_id,
    void*               out_bytes,
    size_t              out_byte_capacity,
    sph_error_t*        out_err);

/* -------------------------------------------------------------------------- */
/* Standalone Cryptographic / Checksum & Scalar Codec Judge Primitives        */
/* -------------------------------------------------------------------------- */

void     sph_blake3_256(const void* data, size_t len, uint8_t out_digest[32]);
uint64_t sph_xxh3_64(const void* data, size_t len);
void     sph_sha256(const void* data, size_t len, uint8_t out_digest[32]);

/* Normative 6-stage binary32 FWHT-64 butterfly (no FMA contraction, * 0.125f) */
void sph_scalar_fwht64_f32(float a[64]);

/* Oracle 1 standalone judge: SPH3V30 split u4 + fp16 scale + 6-stage FWHT-64 */
sph_status_t sph_scalar_decode_sph3_u4_fp16(
    const uint8_t* w_nibbles,
    const uint8_t* sc_fp16_le_bytes,
    const float    lut16[16],
    uint64_t       logical_rows,
    uint64_t       logical_cols,
    uint32_t       fwht_axis,
    float*         out_pre_fwht_optional,
    float*         out_f32);

/* SPH3V30 split int8 + fp16 raw amax (/ 127.0f) + 6-stage FWHT-64 */
sph_status_t sph_scalar_decode_sph3_i8_fp16(
    const int8_t*  w_i8,
    const uint8_t* amax_fp16_le_bytes,
    uint64_t       logical_rows,
    uint64_t       logical_cols,
    uint32_t       fwht_axis,
    float*         out_f32);

/* Oracle 2 standalone block judges: SPH4CPU 34B, 26B, and 66B interleaved blocks */
sph_status_t sph_scalar_decode_sph4_q4_g64_block(
    const uint8_t block34[34],
    const float   lut16[16],
    float         out64[64]);

sph_status_t sph_scalar_decode_sph4_q3_vq_block(
    const uint8_t block26[26],
    const float   vq256[1024],
    float         out64[64]);

sph_status_t sph_scalar_decode_sph4_q8_g64_block(
    const uint8_t block66[66],
    float         out64[64]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_READER_H */
