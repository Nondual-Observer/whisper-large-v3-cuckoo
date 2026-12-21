/*
 * include/sph/sph_format.h — Canonical C11 Binary Framing Header for SPH Unified
 * ==============================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Scope of this header (Step A1):
 *   - Fixed little-endian binary file header (`sph_file_header_t`, 128 bytes)
 *   - Fixed little-endian section directory entry (`sph_section_entry_t`, 80 bytes)
 *   - Legacy container magic constants (`SPH3V30\0`, `SPH4CPU\0`)
 *   - Alignment rules, section IDs, feature/section flags, checksum IDs
 *   - Stable logical dtype IDs, storage codec IDs, transform IDs, aux-stream roles
 *   - Stable error codes (`sph_status_t`) and caller-owned stack error info (`sph_error_t`)
 *
 * Variable catalogs (manifest, tensor views, storage capsules, layer masks, RoPE)
 * are encoded as Deterministic CBOR (RFC 8949) inside sections and are NOT
 * represented as C structs in this framing header.
 */

#ifndef SPH_FORMAT_H
#define SPH_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus) && (__cplusplus >= 201103L)
#  define SPH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#  define SPH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#  define SPH_STATIC_ASSERT(cond, msg) typedef char sph_static_assert_##__LINE__[(cond) ? 1 : -1]
#endif

/* -------------------------------------------------------------------------- */
/* Magic Signatures, Versions, and Alignment Constants                        */
/* -------------------------------------------------------------------------- */

/* 8-byte signature for SPH Unified: 'S','P','H','U','N','I','F','\0' */
#define SPH_UNIFIED_MAGIC_STR      "SPHUNIF"
#define SPH_UNIFIED_MAGIC_U64_LE   ((uint64_t)0x0046494E55485053ULL)

/* Legacy container 8-byte signatures (handled by dedicated legacy readers) */
#define SPH_LEGACY_V30_MAGIC_STR   "SPH3V30"
#define SPH_LEGACY_V30_MAGIC_U64_LE ((uint64_t)0x0030335633485053ULL)

#define SPH_LEGACY_4CPU_MAGIC_STR  "SPH4CPU"
#define SPH_LEGACY_4CPU_MAGIC_U64_LE ((uint64_t)0x0055504334485053ULL)

#define SPH_LEGACY_4F64_MAGIC_STR  "SPH4F64"
#define SPH_LEGACY_4F64_MAGIC_U64_LE ((uint64_t)0x0034364634485053ULL)

#define SPH_FORMAT_MAJOR_V1        1U
#define SPH_FORMAT_MINOR_V0        0U

#define SPH_FILE_HEADER_SIZE       128U
#define SPH_SECTION_ENTRY_SIZE     80U
#define SPH_ERROR_ABI_VERSION      1U

#define SPH_BASE_ALIGNMENT         64U
#define SPH_SIMD_ALIGNMENT_128     128U
#define SPH_SIMD_ALIGNMENT_256     256U
#define SPH_DIRECT_IO_ALIGNMENT    4096U

#define SPH_MAX_TENSOR_RANK_V1     8U
#define SPH_MAX_TENSOR_RANK_RESV   16U

/* -------------------------------------------------------------------------- */
/* Required and Optional File Feature Bitmasks (64-bit)                       */
/* -------------------------------------------------------------------------- */

/* Required features: unknown bit MUST cause reader rejection */
#define SPH_REQ_FEAT_NONE          ((uint64_t)0ULL)
#define SPH_REQ_FEAT_MULTI_SHARD   ((uint64_t)1ULL << 0) /* Logical package spans >1 .sph shard */
#define SPH_REQ_FEAT_ZSTD_SECTIONS ((uint64_t)1ULL << 1) /* Reserved: zstd-compressed metadata/assets */
#define SPH_REQ_FEAT_CAPSULE_IO    ((uint64_t)1ULL << 2) /* Page-aligned streaming capsules present */
#define SPH_REQ_FEAT_KNOWN_MASK_A1 (SPH_REQ_FEAT_MULTI_SHARD | SPH_REQ_FEAT_CAPSULE_IO)

/* Optional features: unknown bit MUST be safely ignored by older readers */
#define SPH_OPT_FEAT_NONE          ((uint64_t)0ULL)
#define SPH_OPT_FEAT_RUNTIME_HINTS ((uint64_t)1ULL << 0)
#define SPH_OPT_FEAT_PROVENANCE    ((uint64_t)1ULL << 1)
#define SPH_OPT_FEAT_PATCH_CATALOG ((uint64_t)1ULL << 2) /* Reserved: logical tensor_id patch sets */
#define SPH_OPT_FEAT_ED25519_SIG   ((uint64_t)1ULL << 3) /* Reserved: detached/section signature */

/* -------------------------------------------------------------------------- */
/* Section Directory Flags and Section Type IDs                               */
/* -------------------------------------------------------------------------- */

#define SPH_SEC_FLAG_NONE          ((uint64_t)0ULL)
#define SPH_SEC_FLAG_CRITICAL      ((uint64_t)1ULL << 0) /* Unknown section with this bit -> reject */
#define SPH_SEC_FLAG_PAGE_ALIGNED  ((uint64_t)1ULL << 1) /* file_offset & stored_bytes aligned to >=4096 */
#define SPH_SEC_FLAG_COMPRESSED    ((uint64_t)1ULL << 2) /* Reserved (out of scope in Step A) */
#define SPH_SEC_FLAG_CBOR          ((uint64_t)1ULL << 3) /* Payload is RFC 8949 Deterministic CBOR */
#define SPH_SEC_FLAG_KNOWN_MASK_V1 (SPH_SEC_FLAG_CRITICAL | SPH_SEC_FLAG_PAGE_ALIGNED | \
                                    SPH_SEC_FLAG_COMPRESSED | SPH_SEC_FLAG_CBOR)

typedef enum sph_section_type {
    SPH_SEC_INVALID          = 0,
    SPH_SEC_MODEL_MANIFEST   = 1,   /* CBOR: package/model/component UUIDs, shards, base digests */
    SPH_SEC_ARCH_CONFIG      = 2,   /* CBOR: open arch_id, layer hyperparams, masks, softmax_scale */
    SPH_SEC_TENSOR_INDEX     = 3,   /* CBOR: storage_objects[] (incl. capsules) + tensor_views[] */
    SPH_SEC_CODEBOOK_BANK    = 4,   /* CBOR index referencing binary LUT / VQ / lattice tables */
    SPH_SEC_TRANSFORM_INDEX  = 5,   /* CBOR: orthogonal transforms, baked|runtime, sign byte refs */
    SPH_SEC_TENSOR_DATA      = 6,   /* Binary: 64B/4096B aligned weight, scale, Lut, sign buffers */
    SPH_SEC_MODEL_ASSETS     = 7,   /* Binary/CBOR: tokenizers, chat templates, mel/DSP passports */
    SPH_SEC_SUBGRAPHS        = 8,   /* CBOR: main, mtp, vision, audio, ple, vae + residency flags */
    SPH_SEC_RUNTIME_HINTS    = 9,   /* CBOR: non-binding default sampling / loop-guard hints */
    SPH_SEC_PROVENANCE       = 10,  /* CBOR: upstream model revision, converter version, stats */
    SPH_SEC_INTEGRITY        = 11,  /* CBOR/Binary: optional full-tree / legacy SHA-256 bridge */
    /* Reserved section IDs (do not renumber; out of scope for Step A execution) */
    SPH_SEC_PATCH_CATALOG    = 12,  /* Reserved: named patch sets targeting executable tensor_id */
    SPH_SEC_ED25519_SIG      = 13   /* Reserved: cryptographic manifest signature */
} sph_section_type_t;

typedef enum sph_checksum_alg {
    SPH_CHECKSUM_NONE        = 0,   /* Allowed only on non-critical sections or lazy TENSOR_DATA */
    SPH_CHECKSUM_BLAKE3_256  = 1,   /* Primary normative 32-byte section digest */
    SPH_CHECKSUM_XXH3_64     = 2,   /* Optional fast non-cryptographic 64-bit checksum (low 8B) */
    SPH_CHECKSUM_SHA256      = 3    /* Legacy bridge to SHA256SUMS.txt only (lazy verification) */
} sph_checksum_alg_t;

/* -------------------------------------------------------------------------- */
/* Logical Element Types, Storage Codecs, Transforms, and Aux Stream Roles    */
/* -------------------------------------------------------------------------- */

typedef enum sph_dtype {
    SPH_DTYPE_INVALID        = 0,
    /* Floating-point types */
    SPH_DTYPE_FP32           = 1,
    SPH_DTYPE_FP16           = 2,
    SPH_DTYPE_BF16           = 3,
    /* Exact integer & boolean types (transforms on these MUST be rejected) */
    SPH_DTYPE_RAW_I8         = 4,
    SPH_DTYPE_RAW_U8         = 5,
    SPH_DTYPE_RAW_I16        = 6,
    SPH_DTYPE_RAW_U16        = 7,
    SPH_DTYPE_RAW_I32        = 8,
    SPH_DTYPE_RAW_U32        = 9,
    SPH_DTYPE_RAW_I64        = 10,
    SPH_DTYPE_RAW_BOOL       = 11,
    /* Reserved microscaling & low-bit floating types (not decoded in Step A) */
    SPH_DTYPE_FP8_E4M3       = 16,
    SPH_DTYPE_FP8_E5M2       = 17,
    SPH_DTYPE_FP4_E2M1       = 18,
    SPH_DTYPE_UE8M0          = 19   /* OCP MX scale byte E in [0..254] -> 2^(E - 127), 255 = NaN */
} sph_dtype_t;

typedef enum sph_codec {
    SPH_CODEC_INVALID             = 0,
    /* Uncompressed direct storage matching logical_dtype */
    SPH_CODEC_RAW                 = 1,
    /* Canonical SPH Unified split-tensor codecs (weights + separate scale tensor) */
    SPH_CODEC_U4_LUT16            = 2,  /* Packed 4-bit nibbles (low=even, high=odd) + 1D LUT16 + scale tensor */
    SPH_CODEC_I8_SYM              = 3,  /* Signed int8 [-127..127] + scale tensor */
    SPH_CODEC_VQ_SIGN_IDX         = 4,  /* Bit-packed signs + uint8 codebook indices (vector_dim >= 1) + scale tensor */
    /* Legacy interleaved / split codecs (for exact SPH3V30 and SPH4CPU readers) */
    SPH_CODEC_LEGACY_SPH3_U4_FP16 = 16, /* SPH3V30: split off_w (u4 nibbles) + off_sc (fp16), group 64 */
    SPH_CODEC_LEGACY_SPH3_I8_FP16 = 17, /* SPH3V30: split off_w (int8) + off_sc (fp16), group 64 */
    SPH_CODEC_LEGACY_SPH4_Q4_G64  = 18, /* SPH4CPU: 34B interleaved block (32B nibbles + 2B fp16 scale) */
    SPH_CODEC_LEGACY_SPH4_Q3_VQ   = 19, /* SPH4CPU: 26B interleaved block (8B signs + 16B vq256 idx + 2B fp16) */
    SPH_CODEC_LEGACY_SPH4_Q8_G64  = 20, /* SPH4CPU: 66B interleaved block (64B int8 + 2B fp16 scale) */
    SPH_CODEC_LEGACY_SPH4_Q5_G64  = 21, /* SPH4F64: 42B block (32B lo4 + 8B hi1 + 2B fp16 scale, q - 15) */
    SPH_CODEC_LEGACY_SPH4_Q6_G64  = 22, /* SPH4F64: 50B block (32B lo4 + 16B hi2 + 2B fp16 scale, q - 31) */
    /* Reserved frontier codecs (recognized by catalog validator, rejected by Step A decoder) */
    SPH_CODEC_HYPERLUT_E8_4B      = 32, /* Reserved: 8D E8 lattice codebook + orientation aux stream */
    SPH_CODEC_FP8_BLOCK2D         = 33, /* Reserved: FP8 E4M3 with 2D tile block_shape (e.g. [128, 128]) */
    SPH_CODEC_MXFP4_BLOCK         = 34, /* Reserved: FP4 E2M1 with UE8M0 scale tensor (block 32) */
    SPH_CODEC_BLOCK_SPARSE        = 35  /* Reserved: block-sparse layout */
} sph_codec_t;

typedef enum sph_transform_alg {
    SPH_TRANSFORM_NONE            = 0,
    SPH_TRANSFORM_FWHT            = 1,  /* Orthonormal Sylvester Fast Walsh-Hadamard (H_N / sqrt(N)) */
    SPH_TRANSFORM_PALEY2          = 2,  /* Reserved/Core: Orthonormal Paley Type-II Hadamard (non-power-of-2) */
    SPH_TRANSFORM_RHT_SIGNS       = 3   /* Explicit byte/bit sign diagonal + Hadamard (never PRNG seed!) */
} sph_transform_alg_t;

typedef enum sph_transform_state {
    SPH_TRANSFORM_STATE_NONE      = 0,
    SPH_TRANSFORM_STATE_BAKED     = 1,  /* Already folded into stored weights; DO NOT re-apply on load */
    SPH_TRANSFORM_STATE_RUNTIME   = 2   /* Applied dynamically by kernel / backend during execution */
} sph_transform_state_t;

typedef enum sph_aux_role {
    SPH_AUX_ROLE_INVALID          = 0,
    SPH_AUX_ROLE_SIGN_BITS        = 1,  /* Explicit sign bitmask stream (e.g. VQ / RHT) */
    SPH_AUX_ROLE_ORIENTATION_IDX  = 2,  /* Lattice orientation / extremum index (e.g. HyperLUT-E8) */
    SPH_AUX_ROLE_OUTLIER_INDICES  = 3,  /* Protected channel / row index vector */
    SPH_AUX_ROLE_OUTLIER_VALUES   = 4,  /* Protected channel / row high-precision payload */
    SPH_AUX_ROLE_ZERO_POINT       = 5   /* Optional asymmetric zero-point tensor */
} sph_aux_role_t;

/* -------------------------------------------------------------------------- */
/* Stable Status / Error Codes and Stack-Allocated Diagnostic Struct          */
/* -------------------------------------------------------------------------- */

typedef enum sph_status {
    SPH_OK                             = 0,
    SPH_ERR_INVALID_ARGUMENT           = 1,
    SPH_ERR_IO_OPEN_FAILED             = 2,
    SPH_ERR_IO_MMAP_FAILED             = 3,
    SPH_ERR_BAD_MAGIC                  = 4,
    SPH_ERR_UNSUPPORTED_VERSION        = 5,
    SPH_ERR_UNSUPPORTED_FEATURE        = 6,  /* Unknown bit in required_features */
    SPH_ERR_TRUNCATED_HEADER           = 7,  /* File shorter than header or directory */
    SPH_ERR_HEADER_CHECKSUM_MISMATCH   = 8,  /* header_blake3 mismatch */
    SPH_ERR_TRUNCATED_DIRECTORY        = 9,  /* Section directory extends past file_size */
    SPH_ERR_RANGE_OUT_OF_BOUNDS        = 10, /* Section, storage object, or view exceeds bounds / overflows u64 */
    SPH_ERR_RANGE_OVERLAP              = 11, /* Illegal overlapping section ranges in file */
    SPH_ERR_BAD_ALIGNMENT              = 12, /* Offset, length, or alignment field violates alignment rule */
    SPH_ERR_UNKNOWN_CRITICAL_SECTION   = 13, /* Unknown section_type with SPH_SEC_FLAG_CRITICAL set */
    SPH_ERR_SECTION_CHECKSUM_MISMATCH  = 14, /* Section BLAKE3 / checksum mismatch */
    SPH_ERR_CBOR_MALFORMED             = 15, /* Invalid CBOR, indefinite length, non-UTF8, or trailing bytes */
    SPH_ERR_CBOR_NON_DETERMINISTIC     = 16, /* Duplicate or non-canonically sorted CBOR map keys */
    SPH_ERR_SCHEMA_VIOLATION           = 17, /* Missing required field, invalid rank/shape/stride, cycle */
    SPH_ERR_TRANSFORM_ON_PARENT        = 18, /* Transform on non-executable parent or aliasing executable views */
    SPH_ERR_INTEGER_TRANSFORM          = 19, /* Orthogonal transform attached to exact integer/bool tensor */
    SPH_ERR_UNSUPPORTED_DTYPE          = 20, /* Reserved or unknown sph_dtype_t requested for decode */
    SPH_ERR_UNSUPPORTED_CODEC          = 21, /* Reserved or unknown sph_codec_t requested for decode */
    SPH_ERR_UNSUPPORTED_VECTOR_DIM     = 22, /* Unknown or unsupported codebook vector_dim */
    SPH_ERR_INVALID_SCALE              = 23, /* Missing scale tensor, mismatched block_shape, or NaN/UE8M0=255 */
    SPH_ERR_LEGACY_JSON_MALFORMED      = 24, /* Malformed JSON header in legacy SPH3V30 or SPH4CPU file */
    SPH_ERR_COMPAT_DIGEST_MISMATCH     = 25, /* Component / patch base_content_digest mismatch */
    SPH_ERR_OUT_OF_MEMORY              = 26
} sph_status_t;

/* Caller-allocated diagnostic record (no heap, no thread_local, no global state) */
typedef struct sph_error {
    uint32_t struct_size;   /* Caller initializes to sizeof(sph_error_t) */
    uint32_t version;       /* Caller initializes to SPH_ERROR_ABI_VERSION (1) */
    int32_t  status;        /* sph_status_t code */
    uint32_t section_type;  /* sph_section_type_t (0 if file-level framing error) */
    uint32_t item_index;    /* Offending directory/storage/tensor index (UINT32_MAX if N/A) */
    uint32_t reserved0;     /* Zeroed by callee */
    uint64_t byte_offset;   /* Exact file byte offset where validation failed */
} sph_error_t;

SPH_STATIC_ASSERT(offsetof(sph_error_t, struct_size) == 0U,
                  "sph_error_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_error_t, version) == 4U,
                  "sph_error_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_error_t, status) == 8U,
                  "sph_error_t.status must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_error_t, section_type) == 12U,
                  "sph_error_t.section_type must be at offset 12");
SPH_STATIC_ASSERT(offsetof(sph_error_t, item_index) == 16U,
                  "sph_error_t.item_index must be at offset 16");
SPH_STATIC_ASSERT(offsetof(sph_error_t, byte_offset) == 24U,
                  "sph_error_t.byte_offset must be at offset 24");
SPH_STATIC_ASSERT(sizeof(sph_error_t) == 32U, "sph_error_t must be 32 bytes");

/* -------------------------------------------------------------------------- */
/* Fixed Little-Endian Wire Framing Structs (Header = 128B, Directory = 80B)  */
/*                                                                            */
/* Natural field alignment yields zero internal compiler padding across C11   */
/* and C++17 ABI targets (enforced via SPH_STATIC_ASSERT on sizeof/offsetof). */
/* Direct memcpy overlay onto wire bytes requires a little-endian target      */
/* (x86_64 and ARM64 on Windows, Linux, macOS, iOS, and Android).             */
/* -------------------------------------------------------------------------- */

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
SPH_STATIC_ASSERT(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
                  "SPH wire framing struct overlay requires a little-endian target");
#elif defined(__BIG_ENDIAN__) || defined(_BIG_ENDIAN)
SPH_STATIC_ASSERT(0, "SPH wire framing struct overlay requires a little-endian target");
#endif

typedef struct sph_file_header {
    uint8_t  magic[8];              /*  0..7   : "SPHUNIF\0" */
    uint16_t major_version;         /*  8..9   : SPH_FORMAT_MAJOR_V1 (1) */
    uint16_t minor_version;         /* 10..11  : SPH_FORMAT_MINOR_V0 (0) */
    uint32_t header_size;           /* 12..15  : 128 */
    uint64_t file_size;             /* 16..23  : Total container file size in bytes */
    uint64_t directory_offset;      /* 24..31  : 64B-aligned byte offset of section directory */
    uint32_t directory_count;       /* 32..35  : Number of sph_section_entry_t entries */
    uint32_t directory_entry_size;  /* 36..39  : 80 */
    uint64_t required_features;     /* 40..47  : Unknown bit -> SPH_ERR_UNSUPPORTED_FEATURE */
    uint64_t optional_features;     /* 48..55  : Unknown bit -> ignored */
    uint32_t shard_index;           /* 56..59  : 0-based shard index */
    uint32_t shard_count;           /* 60..63  : Total shards in logical package (>= 1) */
    uint8_t  model_uuid[16];        /* 64..79  : Logical model package UUID */
    uint8_t  file_uuid[16];         /* 80..95  : Concrete shard file UUID */
    uint8_t  header_blake3[32];     /* 96..127 : BLAKE3-256(header[0..95] || directory_bytes) */
} sph_file_header_t;

SPH_STATIC_ASSERT(sizeof(sph_file_header_t) == SPH_FILE_HEADER_SIZE, "sph_file_header_t must be 128 bytes");
SPH_STATIC_ASSERT(offsetof(sph_file_header_t, file_size) == 16U, "file_size offset");
SPH_STATIC_ASSERT(offsetof(sph_file_header_t, directory_offset) == 24U, "directory_offset offset");
SPH_STATIC_ASSERT(offsetof(sph_file_header_t, required_features) == 40U, "required_features offset");
SPH_STATIC_ASSERT(offsetof(sph_file_header_t, model_uuid) == 64U, "model_uuid offset");
SPH_STATIC_ASSERT(offsetof(sph_file_header_t, header_blake3) == 96U, "header_blake3 offset");

typedef struct sph_section_entry {
    uint32_t section_type;          /*  0..3   : sph_section_type_t */
    uint16_t schema_version;        /*  4..5   : Section payload schema major version (>= 1) */
    uint16_t checksum_alg;          /*  6..7   : sph_checksum_alg_t */
    uint64_t flags;                 /*  8..15  : SPH_SEC_FLAG_* bitmask */
    uint64_t file_offset;           /* 16..23  : Aligned byte offset in file */
    uint64_t stored_bytes;          /* 24..31  : Stored byte length in file */
    uint64_t uncompressed_bytes;    /* 32..39  : Uncompressed length (== stored_bytes if uncompressed) */
    uint32_t alignment;             /* 40..43  : Required power-of-two byte alignment (>= 64) */
    uint32_t reserved0;             /* 44..47  : Must be 0 */
    uint8_t  digest[32];            /* 48..79  : Section digest (BLAKE3-256; zero-padded if <32B) */
} sph_section_entry_t;

SPH_STATIC_ASSERT(sizeof(sph_section_entry_t) == SPH_SECTION_ENTRY_SIZE, "sph_section_entry_t must be 80 bytes");
SPH_STATIC_ASSERT(offsetof(sph_section_entry_t, flags) == 8U, "flags offset");
SPH_STATIC_ASSERT(offsetof(sph_section_entry_t, file_offset) == 16U, "file_offset offset");
SPH_STATIC_ASSERT(offsetof(sph_section_entry_t, alignment) == 40U, "alignment offset");
SPH_STATIC_ASSERT(offsetof(sph_section_entry_t, digest) == 48U, "digest offset");

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_FORMAT_H */
