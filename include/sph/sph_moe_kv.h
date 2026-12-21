/*
 * include/sph/sph_moe_kv.h — Pure C11 Stage E ABI: KV Codecs, Memory Tier Planner,
 *                            QSA/CAT(0) Sparse Attention Index, Capsule MoE Streaming,
 *                            and Qwen3-VL 3D MRoPE Multimodal Views
 * ====================================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Normative invariants enforced by this header (D-01, D-02, D-04, D-05, D-06,
 * D-07, D-08, D-09, D-11, D-12):
 *   - Pure C11 ABI (clean under -std=c11 and -std=c++17 -fno-exceptions -fno-rtti
 *     -Wall -Wextra -Werror -Wpedantic)
 *   - Zero C++, zero wchar_t, zero platform SIMD/GPU headers; UTF-8 file paths only
 *   - Every public input/info struct begins with `uint32_t struct_size; uint32_t version;`
 *   - Opaque handles (`sph_kv_cache_t`, `sph_sparse_index_t`, `sph_moe_engine_t`,
 *     `sph_vl_session_t`); zero thread_local and zero mutable static state
 *   - Pre-flight memory tier budgeting (`D-07`) enforced strictly BEFORE buffer allocation
 *   - RoPE phase floor (`D-11`): `<8-bit` quantization of rotary slots/tails is rejected
 *   - Sparse attention index (`D-07`, `D-12`): `B_sink + B_local + B_topk <= B_total`,
 *     `-inf` only in working score copy, larger-index tie-break, `t in S(t)`, coverage telemetry
 *   - Capsule MoE (`D-05`, `D-07`): 4096B-aligned capsules, fixed LRU slot pool (`0` hot allocs),
 *     unified FP32 router (`topk_f32` smaller-index tie-break) with `FULL == GPU_RAM == GPU_RAM_SSD`
 *   - Multimodal `Qwen3-VL` (`D-06`, `D-07`): strided vision `tensor_view`s, patch-merge,
 *     inline 3D `int32_t rope_axes[8]` separate from scalar `seq_pos`, and explicit vision unload
 */

#ifndef SPH_MOE_KV_H
#define SPH_MOE_KV_H

#include "sph/sph_format.h"
#include "sph/sph_gpu.h"
#include "sph/sph_reader.h"
#include "sph/sph_runtime.h"
#include "sph/sph_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_MOE_KV_ABI_VERSION 1U

/* -------------------------------------------------------------------------- */
/* Opaque Stage E Handles                                                     */
/* -------------------------------------------------------------------------- */

typedef struct sph_kv_cache     sph_kv_cache_t;
typedef struct sph_sparse_index sph_sparse_index_t;
typedef struct sph_moe_engine   sph_moe_engine_t;
typedef struct sph_vl_session   sph_vl_session_t;

/* ========================================================================== */
/* Section 1 — KV Codecs & Pre-Flight Memory Tier Planner (`D-06/D-07/D-11`)  */
/* ========================================================================== */

typedef enum sph_kv_codec_kind {
    SPH_KV_CODEC_FP32          = 0, /* Uncompressed IEEE-754 binary32 (4 B/elem) */
    SPH_KV_CODEC_FP16          = 1, /* Uncompressed IEEE-754 binary16 (2 B/elem) */
    SPH_KV_CODEC_Q8_SYM        = 2, /* Symmetric int8 [-127..127] + group FP16 scale */
    SPH_KV_CODEC_SPLIT_Q4_ROPE = 3, /* 4-bit spherical LUT16 NoPE slice + >=8-bit RoPE tail (D-11) */
    SPH_KV_CODEC_Q4_NOPE       = 4  /* 4-bit spherical LUT16 allowed ONLY when pos_mode == NONE */
} sph_kv_codec_kind_t;

typedef enum sph_kv_pos_mode {
    SPH_KV_POS_NONE  = 0, /* Semantic NoPE / V channel (4-bit allowed) */
    SPH_KV_POS_ROPE  = 1, /* Standard rotary phase channel (<8-bit forbidden per D-11) */
    SPH_KV_POS_YARN  = 2, /* YaRN rotary phase channel (<8-bit forbidden per D-11) */
    SPH_KV_POS_MROPE = 3  /* Multi-axis 3D MRoPE phase channel (<8-bit forbidden per D-11) */
} sph_kv_pos_mode_t;

typedef enum sph_memory_tier {
    SPH_TIER_FULL        = 0, /* All dense weights + all expert capsules + KV in VRAM/hot pool */
    SPH_TIER_GPU_RAM     = 1, /* Hot dense + KV in VRAM; expert capsules resident in host RAM */
    SPH_TIER_GPU_RAM_SSD = 2  /* Hot dense + KV + bounded LRU capsule slots; rest streamed via 4K I/O */
} sph_memory_tier_t;

typedef struct sph_tier_budget_req {
    uint32_t struct_size;             /* Initialize to sizeof(sph_tier_budget_req_t) */
    uint32_t version;                 /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t requested_tier;          /* sph_memory_tier_t */
    uint32_t auto_downgrade;          /* 1 downgrades FULL -> GPU_RAM -> GPU_RAM_SSD; 0 fails strict */
    uint32_t unified_memory;          /* 1 if host RAM & GPU share unified physical pool, else 0 */
    uint32_t num_layers;              /* Transformer layer count (>= 1) */
    uint32_t num_kv_heads;            /* KV head count per layer (>= 1) */
    uint32_t head_dim;                /* Total per-head dimension (>= 1) */
    uint32_t nope_dim;                /* NoPE slice width for SPLIT_Q4_ROPE */
    uint32_t rope_dim;                /* Protected >=8-bit RoPE tail width for SPLIT_Q4_ROPE */
    uint32_t rotary_dim;              /* Active rotary width (must fit in >=8-bit slice per D-11) */
    uint32_t kv_codec;                /* sph_kv_codec_kind_t */
    uint32_t rope_tail_codec;         /* sph_kv_codec_kind_t for RoPE tail (FP16/Q8_SYM/FP32) */
    uint32_t kv_pos_mode;             /* sph_kv_pos_mode_t */
    uint32_t kv_group_size;           /* Quantization group size (e.g. 64 or 32) */
    uint32_t max_seq;                 /* Maximum KV sequence length (>= 1) */
    uint32_t num_experts;             /* Experts per MoE layer (0 for dense models) */
    uint32_t top_k_experts;           /* Active experts per token (0 for dense models) */
    uint32_t min_ssd_capsule_slots;   /* Minimum resident LRU capsule slots required in SSD tier */
    uint32_t reserved0;               /* Zeroed by callee */
    uint64_t dense_weights_bytes;     /* Resident hot non-capsule weights in bytes */
    uint64_t capsule_bytes;           /* 4096B-aligned byte size of one (layer, expert) capsule */
    uint64_t workspace_scratch_bytes; /* Pre-allocated activation scratch bytes */
    uint64_t vram_budget_bytes;       /* Available VRAM budget in bytes */
    uint64_t ram_budget_bytes;        /* Available host RAM budget in bytes */
} sph_tier_budget_req_t;

SPH_STATIC_ASSERT(offsetof(sph_tier_budget_req_t, struct_size) == 0U,
                  "sph_tier_budget_req_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_tier_budget_req_t, version) == 4U,
                  "sph_tier_budget_req_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_tier_budget_req_t, dense_weights_bytes) == 80U,
                  "sph_tier_budget_req_t.dense_weights_bytes must be at offset 80");
SPH_STATIC_ASSERT(sizeof(sph_tier_budget_req_t) == 120U,
                  "sph_tier_budget_req_t must be 120 bytes");

typedef struct sph_tier_budget_plan {
    uint32_t struct_size;          /* Initialize to sizeof(sph_tier_budget_plan_t) */
    uint32_t version;              /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t selected_tier;        /* sph_memory_tier_t */
    uint32_t downgraded;           /* 1 if downgraded from requested_tier, else 0 */
    uint32_t fits_budget;          /* 1 if plan fits within supplied budgets, else 0 */
    uint32_t vram_capsule_slots;   /* Total expert capsule slots placed in VRAM */
    uint32_t ram_capsule_slots;    /* Total expert capsule slots placed in host RAM */
    uint32_t ssd_streaming_active; /* 1 if on-demand 4096B disk streaming is active */
    uint64_t kv_bytes_per_token;   /* Exact KV cache bytes per token across all layers */
    uint64_t kv_total_bytes;       /* Exact KV cache bytes for max_seq across all layers */
    uint64_t total_capsules_bytes; /* Total byte footprint of all expert capsules */
    uint64_t vram_required_bytes;  /* Exact VRAM bytes required by selected_tier */
    uint64_t ram_required_bytes;   /* Exact host RAM bytes required by selected_tier */
} sph_tier_budget_plan_t;

SPH_STATIC_ASSERT(offsetof(sph_tier_budget_plan_t, struct_size) == 0U,
                  "sph_tier_budget_plan_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_tier_budget_plan_t, version) == 4U,
                  "sph_tier_budget_plan_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_tier_budget_plan_t, kv_bytes_per_token) == 32U,
                  "sph_tier_budget_plan_t.kv_bytes_per_token must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_tier_budget_plan_t) == 72U,
                  "sph_tier_budget_plan_t must be 72 bytes");

typedef struct sph_kv_cache_config {
    uint32_t struct_size;          /* Initialize to sizeof(sph_kv_cache_config_t) */
    uint32_t version;              /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t num_layers;           /* Layer count (>= 1) */
    uint32_t num_kv_heads;         /* KV heads per layer (>= 1) */
    uint32_t head_dim;             /* Per-head dimension (>= 1) */
    uint32_t nope_dim;             /* Semantic 4-bit NoPE slice width (for SPLIT_Q4_ROPE) */
    uint32_t rope_dim;             /* Protected >=8-bit RoPE tail width (for SPLIT_Q4_ROPE) */
    uint32_t rotary_dim;           /* Rotary phase width (checked against D-11 precision floor) */
    uint32_t max_seq;              /* Maximum sequence capacity (>= 1) */
    uint32_t codec_kind;           /* sph_kv_codec_kind_t */
    uint32_t rope_tail_codec;      /* sph_kv_codec_kind_t for K RoPE tail (>=8-bit: FP16/Q8/FP32) */
    uint32_t pos_mode;             /* sph_kv_pos_mode_t */
    uint32_t group_size;           /* Group size for Q8_SYM / Q4 LUT16 (e.g. 64 or 32) */
    uint32_t use_fwht64;           /* 1 applies orthonormal FWHT-64 on 64-elem NoPE/V blocks */
    uint64_t memory_budget_bytes;  /* Pre-flight cap (0 = unlimited; checked BEFORE any alloc!) */
    uint64_t allowed_cpu_isa_mask; /* Allowed SPH_CPU_FEAT_* bitmask (default: SPH_CPU_FEAT_ALL) */
} sph_kv_cache_config_t;

SPH_STATIC_ASSERT(offsetof(sph_kv_cache_config_t, struct_size) == 0U,
                  "sph_kv_cache_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_kv_cache_config_t, version) == 4U,
                  "sph_kv_cache_config_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_kv_cache_config_t, memory_budget_bytes) == 56U,
                  "sph_kv_cache_config_t.memory_budget_bytes must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_kv_cache_config_t) == 72U,
                  "sph_kv_cache_config_t must be 72 bytes");

typedef struct sph_kv_variance_stats {
    uint32_t struct_size;      /* Initialize to sizeof(sph_kv_variance_stats_t) */
    uint32_t version;          /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t evaluated_tokens; /* Number of cached token positions evaluated */
    uint32_t within_threshold; /* 1 if |variance_ratio - 1.0f| <= max_abs_deviation, else 0 */
    float    variance_ratio;   /* E[||k_hat||^2] / E[||k||^2] on post-RoPE representation */
    float    corrective_scale; /* Scale 1 / sqrt(raw_variance_ratio) restoring ratio -> 1.0 */
    float    mean_cosine;      /* Mean cosine similarity cos(k, k_hat) across evaluated vectors */
    float    rel_l2_error;     /* Aggregate relative L2 reconstruction error */
    uint64_t allocated_bytes;  /* Exact resident byte footprint of this KV cache */
} sph_kv_variance_stats_t;

SPH_STATIC_ASSERT(offsetof(sph_kv_variance_stats_t, struct_size) == 0U,
                  "sph_kv_variance_stats_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_kv_variance_stats_t, version) == 4U,
                  "sph_kv_variance_stats_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_kv_variance_stats_t, allocated_bytes) == 32U,
                  "sph_kv_variance_stats_t.allocated_bytes must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_kv_variance_stats_t) == 40U,
                  "sph_kv_variance_stats_t must be 40 bytes");

/* ========================================================================== */
/* Section 2 — Sparse Attention Index Plugins `QSA` & `CAT(0)` (`D-07/D-12`)  */
/* ========================================================================== */

typedef enum sph_sparse_index_kind {
    SPH_SPARSE_IDX_QSA  = 0, /* Group-of-4 token index (Qwen4 QSA) */
    SPH_SPARSE_IDX_CAT0 = 1  /* Spherical barycenter + dispersion cone block index CAT(0) */
} sph_sparse_index_kind_t;

typedef enum sph_sparse_policy_mode {
    SPH_SPARSE_MODE_PINNED        = 0, /* Safe default: sink_tokens + local_tokens >= 1 pinned */
    SPH_SPARSE_MODE_STRICT_HF_QSA = 1  /* Upstream HF QSA reproduction: B_sink=0, B_local=0 */
} sph_sparse_policy_mode_t;

typedef enum sph_sparse_score_space {
    SPH_SPARSE_SCORE_NOPE       = 0, /* Semantic NoPE / indexer subspace */
    SPH_SPARSE_SCORE_FULL_QK    = 1, /* Full post-RoPE <q, k> dot-product space */
    SPH_SPARSE_SCORE_ROPE_SPLIT = 2  /* Split NoPE + protected RoPE multi-slot sum */
} sph_sparse_score_space_t;

typedef struct sph_sparse_index_config {
    uint32_t struct_size;          /* Initialize to sizeof(sph_sparse_index_config_t) */
    uint32_t version;              /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t kind;                 /* sph_sparse_index_kind_t (QSA or CAT0) */
    uint32_t mode;                 /* sph_sparse_policy_mode_t (PINNED vs STRICT_HF_QSA) */
    uint32_t group_size;           /* Tokens per block/group (>= 1; 4 for QSA) */
    uint32_t max_selected_groups;  /* B_total pre-allocated group budget (>= 1) */
    uint32_t sink_tokens;          /* Prefix-pinned token count */
    uint32_t local_tokens;         /* Local tail token count (>= 1 mandatory in PINNED mode!) */
    uint32_t topk_tokens;          /* Retrieved middle token budget (B_sink+B_local+B_topk<=B_total) */
    uint32_t score_space;          /* sph_sparse_score_space_t */
    uint32_t max_seq;              /* Max sequence length for 0-alloc working score buffer */
    uint32_t active_on_prefill;    /* 1 if sparse index active during prefill (D-07) */
    uint32_t active_on_decode;     /* 1 if sparse index active during decode (D-07) */
    float    cat0_cone_weight;     /* CAT(0) cone dispersion weight gamma >= 0 (default: 0.25f) */
    uint64_t allowed_cpu_isa_mask; /* Allowed SPH_CPU_FEAT_* bitmask for Stage B topk_f32 */
} sph_sparse_index_config_t;

SPH_STATIC_ASSERT(offsetof(sph_sparse_index_config_t, struct_size) == 0U,
                  "sph_sparse_index_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_sparse_index_config_t, version) == 4U,
                  "sph_sparse_index_config_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_sparse_index_config_t, allowed_cpu_isa_mask) == 56U,
                  "sph_sparse_index_config_t.allowed_cpu_isa_mask must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_sparse_index_config_t) == 64U,
                  "sph_sparse_index_config_t must be 64 bytes");

typedef struct sph_sparse_coverage_telemetry {
    uint32_t struct_size;            /* Initialize to sizeof(sph_sparse_coverage_telemetry_t) */
    uint32_t version;                /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t query_pos;              /* Active query position t */
    uint32_t selected_tokens;        /* |S(t)| selected causal token count */
    uint32_t total_visible_tokens;   /* t + 1 total causally visible tokens */
    float    coverage_ratio;         /* |S(t)| / (t + 1) in (0, 1] */
    float    sink_fraction;          /* Fraction of S(t) in prefix sink zone */
    float    middle_fraction;        /* Fraction of S(t) in middle retrieval zone */
    float    local_fraction;         /* Fraction of S(t) in local recency window */
    float    discarded_attn_mass;    /* Softmax mass of unselected visible groups in [0, 1] */
    float    score_gap;              /* Min selected top-k group score minus max discarded score */
    uint32_t current_token_included; /* 1 iff query_pos t in S(t) */
    uint32_t local_window_complete;  /* 1 iff entire [max(0, t - local_tokens + 1), t] in S(t) */
    uint32_t mode;                   /* Executed sph_sparse_policy_mode_t */
    uint32_t active_on_prefill;      /* Static executed policy flag (D-07 / D-12) */
    uint32_t active_on_decode;       /* Static executed policy flag (D-07 / D-12) */
} sph_sparse_coverage_telemetry_t;

SPH_STATIC_ASSERT(offsetof(sph_sparse_coverage_telemetry_t, struct_size) == 0U,
                  "sph_sparse_coverage_telemetry_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_sparse_coverage_telemetry_t, version) == 4U,
                  "sph_sparse_coverage_telemetry_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_sparse_coverage_telemetry_t) == 64U,
                  "sph_sparse_coverage_telemetry_t must be 64 bytes");

/* ========================================================================== */
/* Section 3 — Capsule MoE Streaming (`D-02`, `D-05`, `D-07`)                 */
/* ========================================================================== */

typedef struct sph_moe_config {
    uint32_t struct_size;            /* Initialize to sizeof(sph_moe_config_t) */
    uint32_t version;                /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t num_layers;             /* 0 = read from ARCH_CONFIG; >0 = validate exact match */
    uint32_t num_experts;            /* 0 = read from ARCH_CONFIG; >0 = validate exact match */
    uint32_t top_k;                  /* 0 = read from ARCH_CONFIG; >0 = validate exact match */
    uint32_t hidden_dim;             /* 0 = read from ARCH_CONFIG; >0 = validate exact match */
    uint32_t ffn_dim;                /* 0 = read from ARCH_CONFIG; >0 = validate exact match */
    uint32_t has_shared_expert;      /* UINT32_MAX = read from ARCH_CONFIG; 0/1 = validate */
    uint32_t tier;                   /* sph_memory_tier_t (FULL / GPU_RAM / GPU_RAM_SSD) */
    uint32_t auto_downgrade;         /* 1 = allow pre-flight tier downgrade; 0 = strict */
    uint32_t resident_capsule_slots; /* Fixed LRU capsule slot pool size in GPU_RAM_SSD tier */
    uint32_t max_seq;                /* KV cache sequence capacity (default: 4096) */
    uint32_t max_batch_tokens;       /* Pre-allocated batch scratch capacity (default: 64) */
    uint32_t backend_kind;           /* sph_runtime_backend_kind_t */
    uint64_t vram_budget_bytes;      /* Pre-flight VRAM budget in bytes (0 = unlimited) */
    uint64_t ram_budget_bytes;       /* Pre-flight RAM budget in bytes (0 = unlimited) */
    uint64_t allowed_cpu_isa_mask;   /* Allowed SPH_CPU_FEAT_* bitmask */
    uint64_t reader_flags;           /* SPH_OPEN_FLAG_* bitmask */
} sph_moe_config_t;

SPH_STATIC_ASSERT(offsetof(sph_moe_config_t, struct_size) == 0U,
                  "sph_moe_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_moe_config_t, version) == 4U,
                  "sph_moe_config_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_moe_config_t, vram_budget_bytes) == 56U,
                  "sph_moe_config_t.vram_budget_bytes must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_moe_config_t) == 88U,
                  "sph_moe_config_t must be 88 bytes");

typedef struct sph_moe_telemetry {
    uint32_t struct_size;            /* Initialize to sizeof(sph_moe_telemetry_t) */
    uint32_t version;                /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t active_tier;            /* Executed sph_memory_tier_t */
    uint32_t downgraded;             /* 1 if pre-flight planner downgraded requested tier */
    uint32_t num_layers;             /* Active MoE layer count */
    uint32_t num_experts;            /* Total experts per layer */
    uint32_t top_k;                  /* Selected experts per token per layer */
    uint32_t resident_capsule_slots; /* Active resident capsule slot count */
    uint64_t capsule_bytes;          /* 4096B-aligned byte size per expert capsule */
    uint64_t cache_hits;             /* Cumulative capsule cache hits */
    uint64_t cache_misses;           /* Cumulative capsule cache misses */
    uint64_t disk_reads;             /* Cumulative 4096B-aligned disk capsule reads */
    uint64_t bytes_read_from_disk;   /* Cumulative bytes streamed via pread / ReadFile */
    uint64_t kv_bytes_allocated;     /* Resident KV cache allocation in bytes */
} sph_moe_telemetry_t;

SPH_STATIC_ASSERT(offsetof(sph_moe_telemetry_t, struct_size) == 0U,
                  "sph_moe_telemetry_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_moe_telemetry_t, version) == 4U,
                  "sph_moe_telemetry_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_moe_telemetry_t, capsule_bytes) == 32U,
                  "sph_moe_telemetry_t.capsule_bytes must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_moe_telemetry_t) == 80U,
                  "sph_moe_telemetry_t must be 80 bytes");

/* ========================================================================== */
/* Section 4 — Multimodal Views & Dynamic 3D MRoPE (`Qwen3-VL`, `D-06/D-07`)  */
/* ========================================================================== */

typedef struct sph_vl_session_config {
    uint32_t struct_size;          /* Initialize to sizeof(sph_vl_session_config_t) */
    uint32_t version;              /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t max_seq;              /* LLM KV cache sequence capacity (default: 4096) */
    uint32_t max_batch_tokens;     /* Pre-allocated LLM batch scratch capacity (default: 64) */
    uint32_t max_vision_patches;   /* Pre-allocated vision encoder patch capacity (default: 256) */
    uint32_t max_visual_tokens;    /* Pre-allocated merged visual token capacity (default: 256) */
    uint32_t backend_kind;         /* sph_runtime_backend_kind_t */
    uint32_t reserved0;            /* Zeroed by callee */
    uint64_t memory_budget_bytes;  /* Pre-flight cap (0 = unlimited; checked BEFORE alloc!) */
    uint64_t allowed_cpu_isa_mask; /* Allowed SPH_CPU_FEAT_* bitmask */
    uint64_t reader_flags;         /* SPH_OPEN_FLAG_* bitmask */
} sph_vl_session_config_t;

SPH_STATIC_ASSERT(offsetof(sph_vl_session_config_t, struct_size) == 0U,
                  "sph_vl_session_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_vl_session_config_t, version) == 4U,
                  "sph_vl_session_config_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_vl_session_config_t, memory_budget_bytes) == 32U,
                  "sph_vl_session_config_t.memory_budget_bytes must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_vl_session_config_t) == 56U,
                  "sph_vl_session_config_t must be 56 bytes");

typedef struct sph_vl_image_input {
    uint32_t     struct_size; /* Initialize to sizeof(sph_vl_image_input_t) */
    uint32_t     version;     /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t     grid_t;      /* Temporal patch grid depth (>= 1; 1 for still image) */
    uint32_t     grid_h;      /* Spatial patch grid height (divisible by merge_size) */
    uint32_t     grid_w;      /* Spatial patch grid width (divisible by merge_size) */
    uint32_t     patch_dim;   /* Input feature dimension per patch */
    uint32_t     merge_size;  /* Spatial merge factor (e.g. 2 -> 2x2 patches per visual token) */
    int32_t      insert_pos;  /* Base 3D MRoPE logical coordinate offset (>= 0) */
    const float* patch_data;  /* Row-major [grid_t * grid_h * grid_w, patch_dim] FP32 patches */
} sph_vl_image_input_t;

SPH_STATIC_ASSERT(offsetof(sph_vl_image_input_t, struct_size) == 0U,
                  "sph_vl_image_input_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_vl_image_input_t, version) == 4U,
                  "sph_vl_image_input_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_vl_image_input_t, patch_data) == 32U,
                  "sph_vl_image_input_t.patch_data must be at offset 32");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_vl_image_input_t) == 40U,
                  "sph_vl_image_input_t must be 40 bytes on 64-bit targets");
#endif

typedef struct sph_vl_telemetry {
    uint32_t struct_size;            /* Initialize to sizeof(sph_vl_telemetry_t) */
    uint32_t version;                /* Initialize to SPH_MOE_KV_ABI_VERSION (1) */
    uint32_t vocab_size;             /* LLM vocabulary size */
    uint32_t hidden_size;            /* LLM hidden dimension */
    uint32_t image_token_id;         /* Placeholder token ID replaced by visual_embeds */
    uint32_t encoded_visual_tokens;  /* Total merged visual tokens currently stored */
    uint32_t consumed_visual_tokens; /* Visual tokens consumed so far by eval_multimodal */
    uint32_t cur_seq_pos;            /* Scalar KV slot sequence cursor (D-06) */
    uint32_t vision_loaded;          /* 1 while vision encoder is resident, 0 after unload */
    uint32_t mrope_sections[3];      /* 3D MRoPE [sec_t, sec_h, sec_w] frequency pair split */
    uint64_t vision_bytes_resident;  /* Resident vision weights + vision scratch (0 after unload!) */
    uint64_t visual_embeds_bytes;    /* Preserved visual embeddings buffer bytes */
    uint64_t kv_bytes_allocated;     /* Resident LLM KV StateSlot[] bytes */
} sph_vl_telemetry_t;

SPH_STATIC_ASSERT(offsetof(sph_vl_telemetry_t, struct_size) == 0U,
                  "sph_vl_telemetry_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_vl_telemetry_t, version) == 4U,
                  "sph_vl_telemetry_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_vl_telemetry_t, vision_bytes_resident) == 48U,
                  "sph_vl_telemetry_t.vision_bytes_resident must be at offset 48");
SPH_STATIC_ASSERT(sizeof(sph_vl_telemetry_t) == 72U,
                  "sph_vl_telemetry_t must be 72 bytes");

/* ========================================================================== */
/* Struct Initializers                                                        */
/* ========================================================================== */

void sph_tier_budget_req_init(sph_tier_budget_req_t* req);
void sph_tier_budget_plan_init(sph_tier_budget_plan_t* plan);
void sph_kv_cache_config_init(sph_kv_cache_config_t* cfg);
void sph_kv_variance_stats_init(sph_kv_variance_stats_t* stats);

void sph_sparse_index_config_init(sph_sparse_index_config_t* cfg);
void sph_sparse_coverage_telemetry_init(sph_sparse_coverage_telemetry_t* tel);

void sph_moe_config_init(sph_moe_config_t* cfg);
void sph_moe_telemetry_init(sph_moe_telemetry_t* tel);

void sph_vl_session_config_init(sph_vl_session_config_t* cfg);
void sph_vl_image_input_init(sph_vl_image_input_t* img);
void sph_vl_telemetry_init(sph_vl_telemetry_t* tel);

/* ========================================================================== */
/* Section 1 API — Pre-Flight Tier Planner & Spherical KV Cache (`0` Allocs)  */
/* ========================================================================== */

/*
 * Computes exact KV cache, resident weight, and expert capsule byte budgets
 * across `FULL / GPU_RAM / GPU_RAM_SSD` with ZERO heap allocations (`D-07`).
 *   - Enforces `D-11` RoPE precision floor (`>= 8-bit` on rotary phase channels).
 *   - Rejects out-of-budget requests with `SPH_ERR_OUT_OF_MEMORY` (or cleanly
 *     downgrades tier when `req->auto_downgrade != 0` and a lower tier fits).
 */
sph_status_t sph_plan_memory_tier(
    const sph_tier_budget_req_t* req,
    sph_tier_budget_plan_t*      out_plan,
    sph_error_t*                 out_err);

/*
 * Pre-flight validates `D-07` budget and `D-11` RoPE precision floor BEFORE
 * performing any heap allocation (`0` allocations on pre-flight rejection!).
 */
sph_status_t sph_kv_cache_create(
    const sph_kv_cache_config_t* cfg,
    sph_kv_cache_t**             out_cache,
    sph_error_t*                 out_err);

void sph_kv_cache_destroy(sph_kv_cache_t* cache);

sph_status_t sph_kv_cache_reset(sph_kv_cache_t* cache);

uint64_t sph_kv_cache_allocated_bytes(const sph_kv_cache_t* cache);

uint32_t sph_kv_cache_used_tokens(
    const sph_kv_cache_t* cache,
    uint32_t              layer_idx);

/* Sets post-RoPE corrective scale multiplier applied to reconstructed K (`1.0f` default). */
sph_status_t sph_kv_cache_set_corrective_scale(
    sph_kv_cache_t* cache,
    float           corrective_scale);

/*
 * Encodes and stores `num_tokens` post-RoPE K and V vectors into `layer_idx` starting
 * at scalar slot `start_pos`. `k_post_rope` and `v_in` have shape
 * `[num_tokens, num_kv_heads * head_dim]`. Strictly `0` heap allocations!
 */
sph_status_t sph_kv_cache_append_kv(
    sph_kv_cache_t* cache,
    uint32_t        layer_idx,
    uint32_t        start_pos,
    uint32_t        num_tokens,
    const float*    k_post_rope,
    const float*    v_in,
    sph_error_t*    out_err);

/*
 * Reconstructs `num_tokens` K (with active `corrective_scale`) and V vectors from
 * `layer_idx` starting at `start_pos` into `out_k` and `out_v`
 * (`[num_tokens, num_kv_heads * head_dim]`). Strictly `0` heap allocations!
 */
sph_status_t sph_kv_cache_read_kv_f32(
    const sph_kv_cache_t* cache,
    uint32_t              layer_idx,
    uint32_t              start_pos,
    uint32_t              num_tokens,
    float*                out_k,
    float*                out_v,
    sph_error_t*          out_err);

/*
 * Measures `variance_ratio = E[||k_hat||^2] / E[||k||^2]`, recommended
 * `corrective_scale`, `mean_cosine`, `rel_l2_error`, and `within_threshold`
 * (`|variance_ratio - 1.0f| <= max_abs_deviation`) on the actual post-RoPE K
 * representation of `layer_idx` against `ref_k_post_rope` (`0` heap allocations!).
 * If `ref_k_post_rope == NULL`, uses accumulated online statistics from `append_kv`.
 */
sph_status_t sph_kv_cache_measure_variance_f32(
    const sph_kv_cache_t*    cache,
    uint32_t                 layer_idx,
    const float*             ref_k_post_rope,
    uint32_t                 num_tokens,
    float                    max_abs_deviation,
    sph_kv_variance_stats_t* out_stats,
    sph_error_t*             out_err);

/* ========================================================================== */
/* Section 2 API — `QSA` & `CAT(0)` Sparse Attention Index (`0` Hot Allocs)   */
/* ========================================================================== */

sph_status_t sph_sparse_index_create(
    const sph_sparse_index_config_t* cfg,
    sph_sparse_index_t**             out_index,
    sph_error_t*                     out_err);

void sph_sparse_index_destroy(sph_sparse_index_t* index);

/*
 * Computes group scores (`0` heap allocations!) for query `q[0..dim-1]` over
 * causal keys `k_seq[0 .. seq_len * dim - 1]`:
 *   - `SPH_SPARSE_IDX_QSA`: max scaled dot-product across tokens in each group of `G`
 *   - `SPH_SPARSE_IDX_CAT0`: spherical barycenter `<q_hat, mu_g> + gamma * cone_radius_g`
 */
sph_status_t sph_sparse_index_score_groups_f32(
    const sph_sparse_index_t* index,
    const float*              q,
    const float*              k_seq,
    uint32_t                  seq_len,
    uint32_t                  dim,
    float                     attn_scale,
    float*                    out_group_scores,
    size_t                    out_group_cap,
    size_t*                   out_num_groups,
    sph_error_t*              out_err);

/*
 * Selects sorted causal token indices `S(t) <= [0, query_pos]` for a single query `t`
 * (`0` heap allocations!):
 *   - Never mutates `raw_group_scores` (`-inf` applied ONLY to internal working copy).
 *   - Tie-break on equal group scores favors LARGER position index (`D-07`).
 *   - In `PINNED` mode, unconditionally includes `query_pos` and all of
 *     `[max(0, query_pos - local_tokens + 1), query_pos]` across all boundary tails.
 *   - Populates quantitative `D-12` coverage telemetry (`out_telemetry` optional).
 */
sph_status_t sph_sparse_index_select_for_query(
    sph_sparse_index_t*              index,
    uint32_t                         query_pos,
    uint32_t                         seq_len,
    const float*                     raw_group_scores,
    size_t                           num_groups,
    uint32_t*                        out_token_indices,
    size_t                           out_cap,
    size_t*                          out_count,
    sph_sparse_coverage_telemetry_t* out_telemetry,
    sph_error_t*                     out_err);

/*
 * Point-wise causal batch selection for prefill / MTP draft verification (`0` allocs!):
 * For EVERY `b` in `[0, batch_size)`, constructs query `t = query_positions[b]`'s own
 * independent set `S(t) <= [0, t]` with `t in S(t)` from row `b` of `raw_group_scores`.
 */
sph_status_t sph_sparse_index_select_for_batch(
    sph_sparse_index_t*              index,
    const uint32_t*                  query_positions,
    size_t                           batch_size,
    uint32_t                         seq_len,
    const float*                     raw_group_scores,
    size_t                           ld_scores,
    size_t                           num_groups,
    uint32_t*                        out_token_indices,
    size_t                           out_row_cap,
    size_t*                          out_counts,
    sph_sparse_coverage_telemetry_t* out_telemetries,
    sph_error_t*                     out_err);

/* ========================================================================== */
/* Section 3 API — Capsule MoE Streaming Engine (`FULL / GPU_RAM / SSD`)      */
/* ========================================================================== */

sph_status_t sph_moe_engine_open(
    const char*             utf8_path,
    const sph_moe_config_t* cfg,
    sph_moe_engine_t**      out_engine,
    sph_error_t*            out_err);

void sph_moe_engine_destroy(sph_moe_engine_t* engine);

/* Resets KV sequence cursor without clearing resident capsule cache (`0` allocs). */
sph_status_t sph_moe_engine_reset_kv(sph_moe_engine_t* engine);

/* Resets both KV sequence cursor and LRU capsule residency/counters (`0` allocs). */
sph_status_t sph_moe_engine_reset_all(sph_moe_engine_t* engine);

uint32_t sph_moe_engine_vocab_size(const sph_moe_engine_t* engine);

sph_status_t sph_moe_engine_get_telemetry(
    const sph_moe_engine_t* engine,
    sph_moe_telemetry_t*    out_telemetry);

sph_status_t sph_moe_engine_get_budget_plan(
    const sph_moe_engine_t* engine,
    sph_tier_budget_plan_t* out_plan);

/*
 * Evaluates `num_tokens` (`M > 1` prefill or `M = 1` decode) through the MoE model
 * with `0` heap allocations (even on `GPU_RAM_SSD` LRU eviction + `pread`/`ReadFile`!):
 *   - Unified FP32 router via Stage B `topk_f32` (smaller-index tie-break, `D-05`):
 *     `100%` identical expert IDs between `M > 1` prefill and step-by-step `M = 1` decode.
 *   - If `out_selected_experts != NULL`, requires
 *     `selected_experts_cap >= num_tokens * num_layers * top_k` and writes selected
 *     expert IDs in `[token, layer, k]` row-major order.
 *   - If `logits_cap >= num_tokens * vocab_size`, writes all `num_tokens` logit rows;
 *     else (`vocab_size <= logits_cap < num_tokens * vocab_size`) writes final token logits.
 */
sph_status_t sph_moe_engine_eval_tokens(
    sph_moe_engine_t* engine,
    const uint32_t*   token_ids,
    size_t            num_tokens,
    float*            out_logits,
    size_t            logits_cap,
    uint32_t*         out_selected_experts,
    size_t            selected_experts_cap,
    sph_error_t*      out_err);

/* ========================================================================== */
/* Section 4 API — `Qwen3-VL` Multimodal Views & 3D MRoPE (`D-06`, `D-07`)    */
/* ========================================================================== */

sph_status_t sph_vl_session_open(
    const char*                    utf8_path,
    const sph_vl_session_config_t* cfg,
    sph_vl_session_t**             out_session,
    sph_error_t*                   out_err);

sph_status_t sph_vl_session_open_memory(
    const void*                    data,
    size_t                         size,
    const sph_vl_session_config_t* cfg,
    sph_vl_session_t**             out_session,
    sph_error_t*                   out_err);

void sph_vl_session_destroy(sph_vl_session_t* session);

/* Resets LLM KV cache and visual token consumption cursor while keeping encoded visual_embeds. */
sph_status_t sph_vl_session_reset_kv(sph_vl_session_t* session);

uint32_t sph_vl_session_vocab_size(const sph_vl_session_t* session);

sph_status_t sph_vl_get_telemetry(
    const sph_vl_session_t* session,
    sph_vl_telemetry_t*     out_telemetry);

/*
 * Runs the strided-view vision encoder + spatial patch merger (`0` heap allocations
 * up to `max_vision_patches` / `max_visual_tokens`!), populating `visual_embeds`
 * and per-visual-token 3D MRoPE coordinates `[insert_pos + t, insert_pos + h, insert_pos + w, 0..0]`.
 */
sph_status_t sph_vl_encode_vision(
    sph_vl_session_t*           session,
    const sph_vl_image_input_t* img,
    uint32_t*                   out_num_visual_tokens,
    sph_error_t*                out_err);

/* Reads back the 3D MRoPE `int32_t rope_axes[8]` generated for encoded visual token `vis_idx`. */
sph_status_t sph_vl_get_visual_rope_axes(
    const sph_vl_session_t* session,
    uint32_t                vis_idx,
    int32_t                 out_axes[SPH_ROPE_MAX_AXES]);

/*
 * Explicitly releases all transient vision encoder weight and activation buffers
 * (`telemetry.vision_bytes_resident` -> `0`, `D-07`) while preserving encoded
 * `visual_embeds`, visual 3D `rope_axes`, and the LLM decoder's `StateSlot[]` KV cache!
 */
sph_status_t sph_vl_unload_vision_encoder(
    sph_vl_session_t* session,
    sph_error_t*      out_err);

/*
 * Evaluates mixed text and visual placeholder tokens (`M > 1` prefill or `M = 1` decode,
 * `0` heap allocations!) using 3D MRoPE (`FP64` `rem2pi`, `D-06` / `D-11`):
 *   - `rope_axes_per_token`: optional `[num_tokens * SPH_ROPE_MAX_AXES]` explicit 3D
 *     coordinates (`[t, h, w, 0..0]` per token); if `NULL`, uses precomputed 3D visual
 *     coordinates for `image_token_id` tokens and monotonic 3D `[pos, pos, pos, 0..0]`
 *     progression for text tokens, strictly separate from scalar KV slot `seq_pos`.
 */
sph_status_t sph_vl_eval_multimodal(
    sph_vl_session_t* session,
    const uint32_t*   token_ids,
    const int32_t*    rope_axes_per_token,
    size_t            num_tokens,
    float*            out_logits,
    size_t            logits_cap,
    sph_error_t*      out_err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_MOE_KV_H */
