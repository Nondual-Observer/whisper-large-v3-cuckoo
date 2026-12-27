/*
 * include/sph/sph_runtime.h — Pure C11 Unified Inference Runtime & Loop Guard ABI (Step D)
 * ========================================================================================
 * Cuckoo Non-Commercial Research License v1.0 (see LICENSE in repository root).
 * No patent license is granted for commercial use.
 * Pending RU Patent Applications (FIPS): 2026137954, 2026137952, 2026138012,
 * 2026138010, 2026138007, 2026138397.
 *
 * Normative invariants enforced by this header (D-01, D-02, D-05, D-06, D-07, D-08, D-12, D-15):
 *   - Pure C11 ABI (clean under -std=c11 and -std=c++17 -fno-exceptions -fno-rtti
 *     -Wall -Wextra -Werror -Wpedantic)
 *   - Zero C++, zero wchar_t, zero platform SIMD/GPU headers; UTF-8 file paths only
 *   - Every public input/info struct begins with `uint32_t struct_size; uint32_t version;`
 *   - Opaque model, session, and standalone loop-guard handles (`sph_runtime_model_t`,
 *     `sph_runtime_session_t`, `sph_loop_guard_t`)
 *   - Pre-flight memory budget enforcement (`D-07`) prior to KV/state allocation
 *   - Zero heap allocations, zero thread_local, and zero mutable static state on decode steps
 *   - Upstream Execution Passport (`SPH_SEC_RUNTIME_HINTS`, `D-15`) & Observer Loop Guard v2
 */

#ifndef SPH_RUNTIME_H
#define SPH_RUNTIME_H

#include "sph/sph_format.h"
#include "sph/sph_gpu.h"
#include "sph/sph_reader.h"
#include "sph/sph_simd.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SPH_RUNTIME_ABI_VERSION 1U

/* -------------------------------------------------------------------------- */
/* Opaque Handles                                                             */
/* -------------------------------------------------------------------------- */

typedef struct sph_runtime_model   sph_runtime_model_t;
typedef struct sph_runtime_session sph_runtime_session_t;
typedef struct sph_loop_guard      sph_loop_guard_t;

/* -------------------------------------------------------------------------- */
/* Backend Selection, Loop Guard Modes, Token Classes, and Telemetry Bitmasks */
/* -------------------------------------------------------------------------- */

typedef enum sph_runtime_backend_kind {
    SPH_RUNTIME_BACKEND_AUTO     = 0, /* Best available backend for model & host */
    SPH_RUNTIME_BACKEND_CPU_SIMD = 1, /* CPU SIMD dispatch via sph_simd_backend_t */
    SPH_RUNTIME_BACKEND_METAL    = 2, /* Apple Metal GPU via sph_gpu_backend_t */
    SPH_RUNTIME_BACKEND_CUDA     = 3  /* NVIDIA CUDA GPU via sph_gpu_backend_t */
} sph_runtime_backend_kind_t;

typedef enum sph_guard_mode {
    SPH_GUARD_MODE_STRICT_PASSPORT = 0, /* --strict-passport: guard off for pure parity */
    SPH_GUARD_MODE_ACTIVE          = 1, /* --loop-guard: active shadow-band damping */
    SPH_GUARD_MODE_DRY_RUN         = 2  /* --loop-guard-dry-run: observe-only telemetry */
} sph_guard_mode_t;

/* Load-time 4-bit character classes for Observer Loop Guard v2 (D-15: 0 word lists) */
#define SPH_TOK_CLS_NONE         ((uint8_t)0U)
#define SPH_TOK_CLS_DELIM_UNCOND ((uint8_t)(1U << 0)) /* \n, \r, ?, !, ;, CJK sentence stops */
#define SPH_TOK_CLS_DELIM_DOT    ((uint8_t)(1U << 1)) /* '.' (closes iff prev lacks NUM) */
#define SPH_TOK_CLS_NUM          ((uint8_t)(1U << 2)) /* ASCII digits 0..9 */
#define SPH_TOK_CLS_PUNCT        ((uint8_t)(1U << 3)) /* Non-content punctuation / whitespace */

/* Observer Loop Guard v2 triggered channel bitmask (D-15) */
#define SPH_LOOP_CH_NONE                  ((uint32_t)0U)
#define SPH_LOOP_CH1_PERIODIC_SLOT        ((uint32_t)(1U << 0)) /* Ch1: Periodic / Slot Frame */
#define SPH_LOOP_CH2_SEGMENT_BARYCENTER   ((uint32_t)(1U << 1)) /* Ch2: Segment Barycenter */
#define SPH_LOOP_CH3_SPHERICAL_CONE       ((uint32_t)(1U << 2)) /* Ch3: Spherical Cone + Novelty */

/* Fixed-width Execution Passport override telemetry bitmask (D-15) */
#define SPH_PASSPORT_OVERRIDE_NONE              ((uint32_t)0U)
#define SPH_PASSPORT_OVERRIDE_DO_SAMPLE         ((uint32_t)(1U << 0))
#define SPH_PASSPORT_OVERRIDE_TEMPERATURE       ((uint32_t)(1U << 1))
#define SPH_PASSPORT_OVERRIDE_TOP_P             ((uint32_t)(1U << 2))
#define SPH_PASSPORT_OVERRIDE_TOP_K             ((uint32_t)(1U << 3))
#define SPH_PASSPORT_OVERRIDE_PRESENCE_PENALTY  ((uint32_t)(1U << 4))
#define SPH_PASSPORT_OVERRIDE_REPEAT_PENALTY    ((uint32_t)(1U << 5))
#define SPH_PASSPORT_OVERRIDE_MAX_NEW_TOKENS    ((uint32_t)(1U << 6))
#define SPH_PASSPORT_OVERRIDE_AUDIO_DITHER      ((uint32_t)(1U << 7))
#define SPH_PASSPORT_OVERRIDE_PP_RESET_ON_THINK ((uint32_t)(1U << 8))
#define SPH_PASSPORT_OVERRIDE_EXTERNAL_PASSPORT ((uint32_t)(1U << 9))
#define SPH_PASSPORT_OVERRIDE_MISSING_FALLBACK  ((uint32_t)(1U << 10))

#define SPH_PASSPORT_MAX_EOS_IDS 8U
#define SPH_ROPE_MAX_AXES        8U

/* -------------------------------------------------------------------------- */
/* Model Open Options & Upstream Execution Passport (`D-15`)                  */
/* -------------------------------------------------------------------------- */

typedef struct sph_runtime_open_opts {
    uint32_t struct_size;  /* Initialize to sizeof(sph_runtime_open_opts_t) */
    uint32_t version;      /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint64_t reader_flags; /* SPH_OPEN_FLAG_* bitmask forwarded to sph_reader */
} sph_runtime_open_opts_t;

SPH_STATIC_ASSERT(offsetof(sph_runtime_open_opts_t, struct_size) == 0U,
                  "sph_runtime_open_opts_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_runtime_open_opts_t, version) == 4U,
                  "sph_runtime_open_opts_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_runtime_open_opts_t) == 16U,
                  "sph_runtime_open_opts_t must be 16 bytes");

typedef struct sph_execution_passport {
    uint32_t struct_size;             /* Initialize to sizeof(sph_execution_passport_t) */
    uint32_t version;                 /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t has_passport;            /* 1 if loaded from Section 9 / external, else 0 */
    uint32_t do_sample;               /* 0 -> strict greedy argmax regardless of temp/top_p/top_k */
    float    temperature;             /* Sampling temperature (>= 0.0f) */
    float    top_p;                   /* Nucleus threshold in (0.0f, 1.0f] */
    uint32_t top_k;                   /* Top-K filter (0 = disabled) */
    float    presence_penalty;        /* Committed-output presence penalty */
    float    repeat_penalty;          /* Multiplicative repetition penalty (> 0.0f) */
    uint32_t max_new_tokens;          /* Factory max_new_tokens hint (0 if unspecified) */
    float    audio_dither;            /* Audio front-end Gaussian dither (1e-5f for cohere_asr) */
    uint32_t pp_reset_on_think;       /* 1 if presence_penalty seen_gen resets at </think> */
    uint32_t has_audio_dither;        /* 1 if processor passport explicitly defines dither */
    uint32_t eos_count;               /* Number of valid entries in eos_ids (0..8) */
    uint32_t eos_ids[SPH_PASSPORT_MAX_EOS_IDS];
    int32_t  bos_token_id;            /* -1 if unspecified */
    int32_t  decoder_start_token_id;  /* -1 if unspecified */
    int32_t  pad_token_id;            /* -1 if unspecified */
    uint32_t think_open_token_id;     /* UINT32_MAX if unspecified */
    uint32_t think_close_token_id;    /* UINT32_MAX if unspecified */
    uint32_t reserved0;               /* Zeroed by callee */
    char     profile_name[32];        /* Selected profile name (e.g. "default", "thinking") */
    char     generation_source[64];   /* Provenance filename (e.g. "generation_config.json") */
    uint8_t  generation_source_sha256[32];
    char     processor_source[64];    /* Provenance filename (e.g. "preprocessor_config.json") */
    uint8_t  processor_source_sha256[32];
} sph_execution_passport_t;

SPH_STATIC_ASSERT(offsetof(sph_execution_passport_t, struct_size) == 0U,
                  "sph_execution_passport_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_execution_passport_t, version) == 4U,
                  "sph_execution_passport_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_execution_passport_t, profile_name) == 112U,
                  "sph_execution_passport_t.profile_name must be at offset 112");
SPH_STATIC_ASSERT(sizeof(sph_execution_passport_t) == 336U,
                  "sph_execution_passport_t must be 336 bytes");

/* -------------------------------------------------------------------------- */
/* StateSlot Inspection, Session Config, and Executed Policy (`D-06/D-07`)    */
/* -------------------------------------------------------------------------- */

typedef struct sph_state_slot_info {
    uint32_t struct_size;     /* Initialize to sizeof(sph_state_slot_info_t) */
    uint32_t version;         /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t layer_idx;       /* 0-based layer index */
    uint32_t codec_id;        /* sph_codec_t backing this state slot */
    uint32_t capacity_tokens; /* Token capacity (or 1 for constant-size recurrent state) */
    uint32_t used_tokens;     /* Active populated token count */
    uint64_t allocated_bytes; /* Exact resident bytes allocated for this slot */
    char     kind[32];        /* Open slot kind: "gqa_k", "gqa_v", "deltanet_s", "cross_k", ... */
    char     slot_name[32];   /* Logical slot name from ARCH_CONFIG / plugin */
    char     pos_mode[16];    /* Positional policy mode: "none", "rope", "yarn", "mrope" */
} sph_state_slot_info_t;

SPH_STATIC_ASSERT(offsetof(sph_state_slot_info_t, struct_size) == 0U,
                  "sph_state_slot_info_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_state_slot_info_t, version) == 4U,
                  "sph_state_slot_info_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_state_slot_info_t, allocated_bytes) == 24U,
                  "sph_state_slot_info_t.allocated_bytes must be at offset 24");
SPH_STATIC_ASSERT(sizeof(sph_state_slot_info_t) == 112U,
                  "sph_state_slot_info_t must be 112 bytes");

typedef struct sph_session_config {
    uint32_t struct_size;                /* Initialize to sizeof(sph_session_config_t) */
    uint32_t version;                    /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t max_seq;                    /* Max sequence capacity (pre-flight checked vs budget) */
    uint32_t max_batch_tokens;           /* Max prefill chunk scratch capacity (0 = auto) */
    uint32_t backend_kind;               /* sph_runtime_backend_kind_t */
    uint32_t guard_mode;                 /* sph_guard_mode_t */
    uint32_t strict_passport_override;   /* 1 permits missing-passport fallback / field overrides */
    uint32_t use_dither_override;        /* 1 overrides passport audio_dither with audio_dither */
    float    audio_dither;               /* Explicit audio dither override (0.0f disables dither) */
    uint32_t num_threads;                /* Worker threads for CPU GEMV/GEMM (0 = auto / 1 = 1T) */
    uint64_t memory_budget_bytes;        /* Pre-flight RAM/VRAM cap in bytes (0 = unlimited) */
    uint64_t allowed_cpu_isa_mask;       /* Allowed SPH_CPU_FEAT_* bitmask (default: ALL) */
    uint64_t audio_dither_seed;          /* Deterministic PRNG seed for audio dither */
    uint64_t random_seed;                /* Deterministic PRNG seed when do_sample != 0 */
    uint32_t passport_override_mask;     /* SPH_PASSPORT_OVERRIDE_* manual override mask */
    uint32_t override_do_sample;         /* Used iff SPH_PASSPORT_OVERRIDE_DO_SAMPLE set */
    float    override_temperature;       /* Used iff SPH_PASSPORT_OVERRIDE_TEMPERATURE set */
    float    override_top_p;             /* Used iff SPH_PASSPORT_OVERRIDE_TOP_P set */
    uint32_t override_top_k;             /* Used iff SPH_PASSPORT_OVERRIDE_TOP_K set */
    float    override_presence_penalty;  /* Used iff SPH_PASSPORT_OVERRIDE_PRESENCE_PENALTY set */
    float    override_repeat_penalty;    /* Used iff SPH_PASSPORT_OVERRIDE_REPEAT_PENALTY set */
    uint32_t override_max_new_tokens;    /* Used iff SPH_PASSPORT_OVERRIDE_MAX_NEW_TOKENS set */
    uint32_t use_explicit_rope_axes;     /* 1 uses explicit rope_axes[8]; 0 uses [seq_pos, 0..0] */
    int32_t  rope_axes[SPH_ROPE_MAX_AXES]; /* Inline D-06 multi-axis RoPE/MRoPE base coordinates */
    uint32_t reserved_rope_pad;          /* Zeroed by callee for 8-byte pointer alignment */
    const char*                     profile_name;      /* Optional passport profile ("thinking") */
    const sph_execution_passport_t* external_passport; /* Optional explicit external passport */
} sph_session_config_t;

SPH_STATIC_ASSERT(offsetof(sph_session_config_t, struct_size) == 0U,
                  "sph_session_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_session_config_t, version) == 4U,
                  "sph_session_config_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_session_config_t, memory_budget_bytes) == 40U,
                  "sph_session_config_t.memory_budget_bytes must be at offset 40");
SPH_STATIC_ASSERT(offsetof(sph_session_config_t, rope_axes) == 108U,
                  "sph_session_config_t.rope_axes must be at offset 108");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(sizeof(sph_session_config_t) == 160U,
                  "sph_session_config_t must be 160 bytes on 64-bit targets");
#endif

typedef struct sph_executed_policy {
    uint32_t struct_size;                /* Initialize to sizeof(sph_executed_policy_t) */
    uint32_t version;                    /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t max_seq;                    /* Active session max_seq capacity */
    uint32_t sink_tokens;                /* Executed attention sink_tokens count */
    uint32_t local_tokens;               /* Executed attention local_tokens count (>= 1) */
    uint32_t topk_tokens;                /* Executed sparse attention topk_tokens (0 if dense) */
    uint32_t active_on_prefill;          /* 1 if sparse/window policy active on prefill */
    uint32_t active_on_decode;           /* 1 if sparse/window policy active on decode */
    float    coverage_ratio;             /* Executed attention token coverage ratio in (0, 1] */
    uint32_t guard_mode;                 /* Active sph_guard_mode_t */
    uint32_t guard_triggers;             /* Total Observer Loop Guard v2 triggers in session */
    uint32_t passport_do_sample;         /* Active effective do_sample (0 or 1) */
    float    passport_temperature;       /* Active effective temperature */
    float    passport_presence_penalty;  /* Active effective presence_penalty */
    uint32_t passport_override;          /* 1 if any passport field/fallback was overridden */
    uint32_t passport_override_mask;     /* SPH_PASSPORT_OVERRIDE_* bitmask */
    uint64_t encoder_bytes_resident;     /* Resident transient encoder bytes (0 after unload) */
    uint64_t kv_bytes_allocated;         /* Total allocated KV + recurrent state bytes */
    char     arch_id[64];                /* Canonical plugin arch_id */
    char     backend_name[32];           /* Selected backend ("neon_dotprod", "metal", ...) */
    char     score_space[32];            /* Attention score space ("full_dense", ...) */
    char     passport_profile[32];       /* Effective passport profile name */
    char     passport_source[64];        /* Effective passport provenance source */
    uint8_t  passport_source_sha256[32]; /* Effective passport SHA-256 digest */
} sph_executed_policy_t;

SPH_STATIC_ASSERT(offsetof(sph_executed_policy_t, struct_size) == 0U,
                  "sph_executed_policy_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_t, version) == 4U,
                  "sph_executed_policy_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_t, encoder_bytes_resident) == 64U,
                  "sph_executed_policy_t.encoder_bytes_resident must be at offset 64");
SPH_STATIC_ASSERT(sizeof(sph_executed_policy_t) == 336U,
                  "sph_executed_policy_t must be 336 bytes");

/* -------------------------------------------------------------------------- */
/* Standalone & Session Observer Loop Guard v2 Configuration & Step Telemetry */
/* -------------------------------------------------------------------------- */

typedef struct sph_loop_guard_config {
    uint32_t       struct_size;           /* Initialize to sizeof(sph_loop_guard_config_t) */
    uint32_t       version;               /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t       hidden_dim;            /* Hidden state dimension D (>= 1) */
    uint32_t       vocab_size;            /* Vocabulary size V (>= 1) for seen_gen bitset */
    uint32_t       window_size;           /* Sliding cone/novelty window W (default: 256) */
    uint32_t       max_period;            /* Max Channel-1 period P_max (default: 128) */
    uint32_t       sacred_floor;          /* Prompt sacred prefix floor (sacred_floor <= shadow_lo) */
    uint32_t       initial_in_reasoning;  /* 1 if generation starts inside <think> reasoning */
    uint32_t       think_open_token_id;   /* Token ID entering reasoning (UINT32_MAX if N/A) */
    uint32_t       think_close_token_id;  /* Token ID closing </think> (UINT32_MAX if N/A) */
    float          ch1_enter_ema;         /* Ch1 hysteresis enter threshold (default: 0.75f) */
    float          ch1_hold_ema;          /* Ch1 hysteresis hold threshold (default: 0.68f) */
    float          ch1_echo_floor;        /* Ch1 elastic state echo cosine floor */
    float          ch2_barycenter_cos;    /* Ch2 segment barycenter cosine floor (default: 0.94f) */
    float          ch2_overlap_min;       /* Ch2 <NUM>-folded token overlap floor (default: 0.50f) */
    float          ch3_r_abs;             /* Ch3 absolute spherical cone R_W threshold */
    float          ch3_delta_r;           /* Ch3 R_base + delta_R concentration rise threshold */
    float          ch3_novelty_max;       /* Ch3 global seen_gen novelty ceiling (default: 0.08f) */
    float          ch3_local_uniq_max;    /* Ch3 local_uniq_W / W collapse ceiling */
    uint32_t       guard_mode;            /* sph_guard_mode_t (ACTIVE / DRY_RUN / STRICT_PASSPORT) */
    const uint8_t* token_classes;         /* Optional [vocab_size] SPH_TOK_CLS_* byte table */
} sph_loop_guard_config_t;

SPH_STATIC_ASSERT(offsetof(sph_loop_guard_config_t, struct_size) == 0U,
                  "sph_loop_guard_config_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_config_t, version) == 4U,
                  "sph_loop_guard_config_t.version must be at offset 4");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == UINT64_MAX)
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_config_t, token_classes) == 80U,
                  "sph_loop_guard_config_t.token_classes must be at offset 80 on 64-bit targets");
SPH_STATIC_ASSERT(sizeof(sph_loop_guard_config_t) == 88U,
                  "sph_loop_guard_config_t must be 88 bytes on 64-bit targets");
#endif

typedef struct sph_loop_guard_step_result {
    uint32_t struct_size;        /* Initialize to sizeof(sph_loop_guard_step_result_t) */
    uint32_t version;            /* Initialize to SPH_RUNTIME_ABI_VERSION (1) */
    uint32_t triggered;          /* 1 if loop detected on this committed token, else 0 */
    uint32_t channel_mask;       /* Bitmask of SPH_LOOP_CH1/CH2/CH3_* channels triggered */
    uint32_t shadow_lo;          /* Actuator band start: sacred_floor <= shadow_lo */
    uint32_t shadow_hi;          /* Actuator band end:   shadow_lo <= shadow_hi <= query_pos */
    uint32_t in_reasoning_phase; /* 1 while in REASONING (<think>), 0 in final OUTPUT */
    uint32_t detected_period;    /* Detected token period (Ch1) or segment lag (Ch2), else 0 */
    uint32_t total_triggers;     /* Cumulative trigger count in this guard instance */
    float    cone_r_w;           /* Current spherical resultant norm R_W(t) in [0, 1] */
    float    global_novelty_w;   /* Fraction of globally unseen tokens in window W */
    float    local_uniq_ratio_w; /* Fraction of distinct tokens local_uniq_W / W */
} sph_loop_guard_step_result_t;

SPH_STATIC_ASSERT(offsetof(sph_loop_guard_step_result_t, struct_size) == 0U,
                  "sph_loop_guard_step_result_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_step_result_t, version) == 4U,
                  "sph_loop_guard_step_result_t.version must be at offset 4");
SPH_STATIC_ASSERT(sizeof(sph_loop_guard_step_result_t) == 48U,
                  "sph_loop_guard_step_result_t must be 48 bytes");

/* -------------------------------------------------------------------------- */
/* Struct Initialization Helpers                                              */
/* -------------------------------------------------------------------------- */

void sph_runtime_open_opts_init(sph_runtime_open_opts_t* opts);
void sph_execution_passport_init(sph_execution_passport_t* passport);
void sph_state_slot_info_init(sph_state_slot_info_t* info);
void sph_session_config_init(sph_session_config_t* cfg);
void sph_executed_policy_init(sph_executed_policy_t* policy);
void sph_loop_guard_config_init(sph_loop_guard_config_t* cfg);
void sph_loop_guard_step_result_init(sph_loop_guard_step_result_t* res);

/* -------------------------------------------------------------------------- */
/* Model Lifecycle & Metadata Query API                                       */
/* -------------------------------------------------------------------------- */

sph_status_t sph_runtime_model_open(
    const char*                    path_utf8,
    const sph_runtime_open_opts_t* opts,
    sph_runtime_model_t**          out_model,
    sph_error_t*                   out_err);

/* Caller must keep [data, data + size) alive until sph_runtime_model_close(). */
sph_status_t sph_runtime_model_open_memory(
    const void*                    data,
    size_t                         size,
    const sph_runtime_open_opts_t* opts,
    sph_runtime_model_t**          out_model,
    sph_error_t*                   out_err);

void sph_runtime_model_close(sph_runtime_model_t* model);

/* Returns canonical plugin arch_id ("qwen35_hybrid", "dense_decoder", "cohere_asr") or "". */
const char* sph_runtime_model_arch_id(const sph_runtime_model_t* model);

/* Returns model vocabulary size (0 if model == NULL). */
uint32_t sph_runtime_model_vocab_size(const sph_runtime_model_t* model);

sph_status_t sph_runtime_model_passport(
    const sph_runtime_model_t* model,
    sph_execution_passport_t*  out_passport);

/* -------------------------------------------------------------------------- */
/* Session Lifecycle, Pre-Flight Memory Budget (`D-07`), and `StateSlot[]`    */
/* -------------------------------------------------------------------------- */

/*
 * Creates an isolated reentrant inference session.
 * Performs exact pre-flight memory calculation (`D-07`) BEFORE allocating KV cache,
 * recurrent states, or scratch workspaces: if `config->memory_budget_bytes > 0` and
 * required session + resident bytes exceed the budget, fails immediately with
 * `SPH_ERR_OUT_OF_MEMORY` without allocating KV/state buffers.
 */
sph_status_t sph_runtime_session_create(
    const sph_runtime_model_t*  model,
    const sph_session_config_t* config,
    sph_runtime_session_t**     out_session,
    sph_error_t*                out_err);

void sph_runtime_session_destroy(sph_runtime_session_t* session);

/* Resets KV positions, recurrent states, and loop-guard state with 0 heap allocations. */
sph_status_t sph_runtime_session_reset(sph_runtime_session_t* session);

uint32_t sph_runtime_session_slot_count(const sph_runtime_session_t* session);

sph_status_t sph_runtime_session_get_slot_info(
    const sph_runtime_session_t* session,
    uint32_t                     slot_index,
    sph_state_slot_info_t*       out_info);

sph_status_t sph_runtime_get_executed_policy(
    const sph_runtime_session_t* session,
    sph_executed_policy_t*       out_policy);

/*
 * Sets explicit multi-axis RoPE / MRoPE coordinates (`D-06` `int32_t rope_axes[8]`)
 * for subsequent token evaluations (`0` heap allocations). Passing `axes == NULL`
 * restores automatic `[seq_pos, 0..0]` scalar progression.
 */
sph_status_t sph_runtime_set_rope_axes(
    sph_runtime_session_t* session,
    const int32_t          axes[SPH_ROPE_MAX_AXES]);

/* -------------------------------------------------------------------------- */
/* Unified Decoder Prefill / Decode & Passport-Governed Sampling (`0` Allocs) */
/* -------------------------------------------------------------------------- */

/*
 * Evaluates `num_tokens` sequential tokens (`M > 1` prefill or `M = 1` decode).
 *   - Requires `num_tokens >= 1`, `out_logits != NULL`, and `logits_cap >= vocab_size`.
 *   - If `logits_cap >= num_tokens * vocab_size`, writes all `num_tokens` logit rows
 *     contiguously (`out_logits[m * vocab_size .. (m + 1) * vocab_size - 1]`).
 *   - Otherwise (`vocab_size <= logits_cap < num_tokens * vocab_size`), writes the
 *     final token's logits into `out_logits[0 .. vocab_size - 1]`.
 *   - Performs ZERO heap allocations on `M = 1` decode steps (and up to `max_batch_tokens`).
 */
sph_status_t sph_runtime_eval_tokens(
    sph_runtime_session_t* session,
    const uint32_t*        token_ids,
    size_t                 num_tokens,
    float*                 out_logits,
    size_t                 logits_cap,
    sph_error_t*           out_err);

/*
 * Selects the next committed output token under the session's `D-15` Execution Passport
 * and updates committed-only `seen_gen` & `Observer Loop Guard v2` state (`0` heap allocs):
 *   - When effective `do_sample == 0`: executes strict deterministic greedy selection via
 *     backend `topk_f32(..., k = 1)` (smaller-index tie-break) regardless of `temperature`.
 *   - `out_guard` is optional (may be NULL; if non-NULL, populated with step guard telemetry).
 */
sph_status_t sph_runtime_sample_next(
    sph_runtime_session_t*        session,
    const float*                  logits,
    size_t                        vocab_size,
    uint32_t*                     out_token_id,
    sph_loop_guard_step_result_t* out_guard,
    sph_error_t*                  out_err);

/* -------------------------------------------------------------------------- */
/* ASR Audio Encoder, Explicit Encoder Unload (`D-07`), and Decoder Step API  */
/* -------------------------------------------------------------------------- */

/*
 * Runs 16 kHz mono PCM through configurable dither (`1e-5f` default for `cohere_asr`),
 * preemphasis `0.97`, 512-pt Hann STFT, 128-bin Slaney log-mel + per-feature norm,
 * FastConformer subsampler + Conformer blocks, and populates cross-attention KV slots.
 */
sph_status_t sph_runtime_audio_encode_pcm(
    sph_runtime_session_t* session,
    const float*           pcm_16khz,
    size_t                 num_samples,
    size_t*                out_enc_frames,
    sph_error_t*           out_err);

/*
 * Explicitly releases resident encoder weights and encoder activation buffers
 * (`policy.encoder_bytes_resident` transitions to `0`) while preserving precomputed
 * cross-attention KV slots for subsequent `sph_runtime_asr_decode_step()` calls (`D-07`).
 */
sph_status_t sph_runtime_unload_encoder(
    sph_runtime_session_t* session,
    sph_error_t*           out_err);

/*
 * Evaluates a single ASR autoregressive decoder step attending over cached self-KV and
 * preserved cross-attention KV (`0` heap allocations on the decode step!).
 */
sph_status_t sph_runtime_asr_decode_step(
    sph_runtime_session_t* session,
    uint32_t               token_id,
    float*                 out_logits,
    size_t                 logits_cap,
    sph_error_t*           out_err);

/* -------------------------------------------------------------------------- */
/* Standalone `Observer Loop Guard v2` C11 API (`D-15`, `0` Step Allocations) */
/* -------------------------------------------------------------------------- */

sph_status_t sph_loop_guard_create(
    const sph_loop_guard_config_t* cfg,
    sph_loop_guard_t**             out_guard,
    sph_error_t*                   out_err);

sph_status_t sph_loop_guard_reset(sph_loop_guard_t* guard);

void sph_loop_guard_destroy(sph_loop_guard_t* guard);

sph_status_t sph_loop_guard_set_reasoning_phase(
    sph_loop_guard_t* guard,
    uint32_t          in_reasoning);

sph_status_t sph_loop_guard_set_sacred_floor(
    sph_loop_guard_t* guard,
    uint32_t          sacred_floor);

/*
 * Observes one committed generated token (`token_id` at `query_pos`) and its
 * final pre-logit hidden vector `hidden_state[0 .. hidden_dim - 1]`.
 * Strictly ZERO heap allocations, ZERO global/thread_local mutations, and guaranteed
 * shadow invariant `sacred_floor <= shadow_lo <= shadow_hi <= query_pos`.
 */
sph_status_t sph_loop_guard_observe_token(
    sph_loop_guard_t*             guard,
    uint32_t                      token_id,
    uint32_t                      query_pos,
    const float*                  hidden_state,
    size_t                        hidden_dim,
    sph_loop_guard_step_result_t* out_result,
    sph_error_t*                  out_err);

/* -------------------------------------------------------------------------- */
/* Phase P2 (`v1.2a-GPU-Sprint`) Resident GPU Session & Offload C11 ABI       */
/*                                                                            */
/* Strictly additive companion API (`D-19`). All new structs and signatures   */
/* use fixed-width types (`uint32_t`, `uint64_t`, `float`, pointers; NO       */
/* `enum`, `long`, or `size_t`). Frozen v1.0.1 / v1.1 structs are unchanged.  */
/* -------------------------------------------------------------------------- */

#define SPH_RUNTIME_GPU_V12_ABI_VERSION 1U

/* Residency tier codes reported in `sph_gpu_residency_stats_v12_t.residency_tier` */
#define SPH_GPU_RESIDENCY_CPU_ONLY 0U
#define SPH_GPU_RESIDENCY_GPU_RAM  1U
#define SPH_GPU_RESIDENCY_FULL     2U

/* Option bitflags for `sph_gpu_session_options_v12_t.flags` */
#define SPH_GPU_OPT_V12_NONE               0U
#define SPH_GPU_OPT_V12_FORCE_RAW_WIRE     (1U << 0) /* Disable ephemeral intra-session swizzle */
#define SPH_GPU_OPT_V12_ALLOW_SWIZZLE      (1U << 1) /* Enable ephemeral VRAM swizzle if supported */
#define SPH_GPU_OPT_V12_DISABLE_CUDA_GRAPH (1U << 2) /* Bypass CUDA Graph capture even in FULL M=1 */
#define SPH_GPU_OPT_V12_FORCE_SINGLE_BUF   (1U << 3) /* Disable 2x S_t ping-pong (pre-validated path) */
#define SPH_GPU_OPT_V12_TURBO_FP16         (1U << 4) /* FP16 Tensor Core / Metal half8x8 + universal SWZ4 (FP32 accum & GDN state) */
#define SPH_GPU_OPT_V12_HOST_EMBED_TABLE   (1U << 5) /* Keep embed_tokens on host RAM under FULL GPU layer offload (5-6 GiB VRAM 9B) */
#define SPH_GPU_OPT_V12_AUTO_PREFER_GPU    (1U << 6) /* Resolve SPH_RUNTIME_BACKEND_AUTO to CUDA -> Metal -> CPU_SIMD */

typedef struct sph_gpu_session_options_v12 {
    uint32_t struct_size;             /* Initialize to sizeof(sph_gpu_session_options_v12_t) */
    uint32_t version;                 /* Initialize to SPH_RUNTIME_GPU_V12_ABI_VERSION (1U) */
    uint32_t max_gpu_layers;          /* UINT32_MAX = auto-fit in VRAM budget; 0 = CPU-only */
    uint32_t flags;                   /* Bitmask of SPH_GPU_OPT_V12_* */
    uint64_t gpu_memory_budget_bytes; /* 0 = auto (75% of device VRAM / working set) */
    uint32_t activation_mode;         /* CPU fallback/tail layers: SPH_ACT_MODE_* (GPU always STRICT_F32) */
    uint32_t lm_head_mode;            /* CPU fallback/tail lm_head: SPH_ACT_MODE_* */
    uint32_t reserved0;
    uint32_t reserved1;
} sph_gpu_session_options_v12_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_session_options_v12_t, struct_size) == 0U,
                  "sph_gpu_session_options_v12_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_session_options_v12_t, version) == 4U,
                  "sph_gpu_session_options_v12_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_session_options_v12_t, gpu_memory_budget_bytes) == 16U,
                  "sph_gpu_session_options_v12_t.gpu_memory_budget_bytes must be at offset 16");
SPH_STATIC_ASSERT(sizeof(sph_gpu_session_options_v12_t) == 40U,
                  "sph_gpu_session_options_v12_t must be 40 bytes");

typedef struct sph_gpu_residency_stats_v12 {
    uint32_t struct_size;        /* Initialize to sizeof(sph_gpu_residency_stats_v12_t) */
    uint32_t version;            /* Initialize to SPH_RUNTIME_GPU_V12_ABI_VERSION (1U) */
    uint32_t residency_tier;     /* SPH_GPU_RESIDENCY_CPU_ONLY | GPU_RAM | FULL */
    uint32_t total_layers;       /* Model transformer layer count L */
    uint32_t gpu_layers;         /* Layers resident on GPU [0 .. gpu_layers - 1] */
    uint32_t cpu_layers;         /* Tail layers executed on CPU [gpu_layers .. L - 1] */
    uint32_t unified_memory;     /* 1 on Apple Silicon / unified memory hosts */
    uint32_t cuda_graph_active;  /* 1 if CUDA Graph FULL M=1 capture is enabled/active */
    uint32_t swizzle_active;     /* 1 if ephemeral intra-session Q5/Q6 VRAM swizzle is active */
    uint32_t pingpong_active;    /* 1 if fault-safe 2x S_t ping-pong state buffers are active */
    uint64_t vram_weights_bytes; /* Static model weights resident in VRAM */
    uint64_t vram_state_bytes;   /* KV + S_t (+ ping-pong) + conv_hist in VRAM */
    uint64_t vram_scratch_bytes; /* Pre-allocated resident activation & control scratch in VRAM */
    uint64_t vram_budget_bytes;  /* Effective VRAM budget after safety headroom */
    uint64_t vram_total_bytes;   /* Device reported total VRAM / recommendedMaxWorkingSetSize */
    uint64_t cpu_fallback_bytes; /* State bytes allocated on host CPU for tail layers */
} sph_gpu_residency_stats_v12_t;

SPH_STATIC_ASSERT(offsetof(sph_gpu_residency_stats_v12_t, struct_size) == 0U,
                  "sph_gpu_residency_stats_v12_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_gpu_residency_stats_v12_t, version) == 4U,
                  "sph_gpu_residency_stats_v12_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_gpu_residency_stats_v12_t, vram_weights_bytes) == 40U,
                  "sph_gpu_residency_stats_v12_t.vram_weights_bytes must be at offset 40");
SPH_STATIC_ASSERT(sizeof(sph_gpu_residency_stats_v12_t) == 88U,
                  "sph_gpu_residency_stats_v12_t must be 88 bytes");

void sph_gpu_session_options_v12_init(sph_gpu_session_options_v12_t* opts);
void sph_gpu_residency_stats_v12_init(sph_gpu_residency_stats_v12_t* stats);

/*
 * Creates a session with upfront GPU layer offload planning (`D-19`) strictly
 * BEFORE allocating per-layer VRAM weights, KV/DeltaNet state, or CPU fallback
 * workspaces (no late setter mutation after allocation).
 * Passing `gpu_opts == NULL` uses auto VRAM planning with 25% safety headroom.
 */
sph_status_t sph_runtime_session_create_v12(
    const sph_runtime_model_t*           model,
    const sph_session_config_t*          config,
    const sph_gpu_session_options_v12_t* gpu_opts,
    sph_runtime_session_t**              out_session,
    sph_error_t*                         out_err);

/* Queries the realized GPU residency tier, layer split, and VRAM byte accounting. */
sph_status_t sph_runtime_get_gpu_residency_v12(
    const sph_runtime_session_t*   session,
    sph_gpu_residency_stats_v12_t* out_stats);

/* ========================================================================== */
/* Phase P3a (`v1.2b-Speculative-MTP`) Additive Speculative C11 API (`D-20`)  */
/* ========================================================================== */
/*
 * Strictly additive per `D-20`: frozen v1.0.1 / v1.1 / v1.2a structs remain
 * byte-identical. Uses exclusively fixed-width C11 types (`uint32_t`,
 * `uint64_t`, `int32_t`, `float`, pointers — zero `size_t`, `enum`, `bool`,
 * `long`, or `wchar_t`).
 */

#define SPH_RUNTIME_SPEC_V12B_ABI_VERSION  1U
#define SPH_SPEC_MAX_DRAFT_LEN             8U
#define SPH_SPEC_Q_SUPP_MAX                128U

/* Option bitflags for `sph_spec_session_options_v12b_t.spec_flags` */
#define SPH_SPEC_OPT_V12B_NONE             0U
#define SPH_SPEC_OPT_V12B_FORCE_MTP_CPU    (1U << 0) /* Keep MTP weights/KV on CPU even on FULL GPU */
#define SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT (1U << 1) /* Force argmax Dirac-delta MTP drafts at T > 0 */
#define SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT   (1U << 2) /* Throughput-guided adaptive draft depth K in [0..K_max] */
#define SPH_SPEC_OPT_V12B_MTP_CAP_1        (1U << 3) /* Cap MTP draft depth K_mtp <= 1 while Sphota uses full max_draft_len */
#define SPH_SPEC_OPT_V12B_MTP_CAP_2        (1U << 4) /* Cap MTP draft depth K_mtp <= 2 while Sphota uses full max_draft_len */
#define SPH_SPEC_OPT_V12B_SPHOTA_PROMPT_N2 (1U << 5) /* Opt-in Edit-Copy: allow Sphota n=2..3 matches strictly inside prompt span */
#define SPH_SPEC_OPT_V12B_SPHOTA_PROMPT_N3 (1U << 6) /* Opt-in Edit-Copy: allow Sphota n=3 matches strictly inside prompt span */
#define SPH_SPEC_OPT_V12B_VALID_MASK       (SPH_SPEC_OPT_V12B_FORCE_MTP_CPU |    \
                                            SPH_SPEC_OPT_V12B_MTP_GREEDY_DRAFT | \
                                            SPH_SPEC_OPT_V12B_ADAPTIVE_DRAFT |   \
                                            SPH_SPEC_OPT_V12B_MTP_CAP_1 |        \
                                            SPH_SPEC_OPT_V12B_MTP_CAP_2 |        \
                                            SPH_SPEC_OPT_V12B_SPHOTA_PROMPT_N2 | \
                                            SPH_SPEC_OPT_V12B_SPHOTA_PROMPT_N3)

/* Draft source identifiers (`draft_source`) */
#define SPH_SPEC_SOURCE_NONE               0U
#define SPH_SPEC_SOURCE_SPHOTA             1U
#define SPH_SPEC_SOURCE_MTP                2U

/* Draft stop reason identifiers (`stop_reason`) */
#define SPH_SPEC_STOP_NONE                 0U
#define SPH_SPEC_STOP_MAX_LEN              1U
#define SPH_SPEC_STOP_EOS                  2U
#define SPH_SPEC_STOP_SEQ_LIMIT            3U
#define SPH_SPEC_STOP_NO_MATCH             4U
#define SPH_SPEC_STOP_LOOP_GUARD_SHADOW    5U
#define SPH_SPEC_STOP_LOW_CONFIDENCE       6U

typedef struct sph_spec_session_options_v12b {
    uint32_t struct_size;                /* Initialize to sizeof(sph_spec_session_options_v12b_t) */
    uint32_t version;                    /* Initialize to SPH_RUNTIME_SPEC_V12B_ABI_VERSION (1U) */
    uint32_t sphota_enabled;             /* 0U or 1U */
    uint32_t sphota_slots;               /* 0U (= default 65536U) or pow2 in [64, 1<<20] */
    uint32_t sphota_min_order;           /* 4U..8U (default 4U) */
    uint32_t sphota_max_order;           /* min_order..8U (default 8U) */
    uint32_t mtp_enabled;                /* 0U or 1U */
    uint32_t max_draft_len;              /* K_max in [0U, SPH_SPEC_MAX_DRAFT_LEN] (init sets 0U; set 1U..8U, e.g. 4U, to enable spec) */
    uint32_t mtp_draft_vocab_limit;      /* 0U (= full V) or [1U, V] */
    uint32_t mtp_draft_vocab_fast_limit; /* 0U or [1U, min(limit, V)] */
    uint32_t spec_flags;                 /* Bitmask of SPH_SPEC_OPT_V12B_* */
    uint32_t reserved0;                  /* MUST be 0U */
} sph_spec_session_options_v12b_t;

SPH_STATIC_ASSERT(offsetof(sph_spec_session_options_v12b_t, struct_size) == 0U,
                  "sph_spec_session_options_v12b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_spec_session_options_v12b_t, version) == 4U,
                  "sph_spec_session_options_v12b_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_spec_session_options_v12b_t, max_draft_len) == 28U,
                  "sph_spec_session_options_v12b_t.max_draft_len must be at offset 28");
SPH_STATIC_ASSERT(sizeof(sph_spec_session_options_v12b_t) == 48U,
                  "sph_spec_session_options_v12b_t must be 48 bytes");

typedef struct sph_spec_draft_result_v12b {
    uint32_t struct_size;                         /* Initialize to sizeof(sph_spec_draft_result_v12b_t) */
    uint32_t version;                             /* Initialize to SPH_RUNTIME_SPEC_V12B_ABI_VERSION (1U) */
    uint32_t num_drafts;                          /* 0..K_max */
    uint32_t draft_source;                        /* SPH_SPEC_SOURCE_* */
    uint32_t matched_order;                       /* Sphota n-gram match order (0 for MTP/NONE) */
    uint32_t stop_reason;                         /* SPH_SPEC_STOP_* */
    uint32_t draft_ids[SPH_SPEC_MAX_DRAFT_LEN];   /* Proposed draft token IDs */
    float    draft_probs[SPH_SPEC_MAX_DRAFT_LEN]; /* q_j(d_j) in (0, 1] */
    uint32_t q_supp_lens[SPH_SPEC_MAX_DRAFT_LEN]; /* Support size |S_j| in [1, SPH_SPEC_Q_SUPP_MAX] */
} sph_spec_draft_result_v12b_t;

SPH_STATIC_ASSERT(offsetof(sph_spec_draft_result_v12b_t, struct_size) == 0U,
                  "sph_spec_draft_result_v12b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_spec_draft_result_v12b_t, draft_ids) == 24U,
                  "sph_spec_draft_result_v12b_t.draft_ids must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_spec_draft_result_v12b_t, draft_probs) == 56U,
                  "sph_spec_draft_result_v12b_t.draft_probs must be at offset 56");
SPH_STATIC_ASSERT(offsetof(sph_spec_draft_result_v12b_t, q_supp_lens) == 88U,
                  "sph_spec_draft_result_v12b_t.q_supp_lens must be at offset 88");
SPH_STATIC_ASSERT(sizeof(sph_spec_draft_result_v12b_t) == 120U,
                  "sph_spec_draft_result_v12b_t must be 120 bytes");

typedef struct sph_spec_step_result_v12b {
    uint32_t struct_size;                                /* Initialize to sizeof(sph_spec_step_result_v12b_t) */
    uint32_t version;                                    /* Initialize to SPH_RUNTIME_SPEC_V12B_ABI_VERSION (1U) */
    uint32_t num_drafted;                                /* Draft tokens K proposed (0..K_max) */
    uint32_t num_verified;                               /* Tokens M = 1 + K verified */
    uint32_t num_committed;                              /* Output tokens n_eff committed (1..M) */
    uint32_t draft_source;                               /* SPH_SPEC_SOURCE_* */
    uint32_t loop_guard_truncated;                       /* 1U if truncated by active Loop Guard */
    uint32_t eos_hit;                                    /* 1U if an EOS token was committed */
    uint32_t committed_ids[SPH_SPEC_MAX_DRAFT_LEN + 1U]; /* Committed output tokens [0..num_committed-1] */
    uint32_t reserved0;
} sph_spec_step_result_v12b_t;

SPH_STATIC_ASSERT(offsetof(sph_spec_step_result_v12b_t, struct_size) == 0U,
                  "sph_spec_step_result_v12b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_spec_step_result_v12b_t, committed_ids) == 32U,
                  "sph_spec_step_result_v12b_t.committed_ids must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_spec_step_result_v12b_t) == 72U,
                  "sph_spec_step_result_v12b_t must be 72 bytes");

typedef struct sph_spec_stats_v12b {
    uint32_t struct_size;            /* Initialize to sizeof(sph_spec_stats_v12b_t) */
    uint32_t version;                /* Initialize to SPH_RUNTIME_SPEC_V12B_ABI_VERSION (1U) */
    uint32_t mtp_active;             /* 1U if native MTP is active on this session */
    uint32_t mtp_resident_on_gpu;    /* 1U if MTP weights+KV+scratch live in GPU VRAM */
    uint32_t sphota_active;          /* 1U if TNR Sphota v2 is active on this session */
    uint32_t max_draft_len;          /* Configured K_max (0..8) */
    uint64_t accepted_tokens;        /* Total accepted draft tokens */
    uint64_t verified_tokens;        /* Total verified draft tokens */
    uint64_t draft_steps;            /* Total generate_spec_step calls */
    uint64_t sphota_hits;            /* Draft calls answered by Sphota v2 */
    uint64_t sphota_accepted;        /* Accepted draft tokens from Sphota v2 */
    uint64_t mtp_calls;              /* Draft calls answered by MTP */
    uint64_t mtp_accepted;           /* Accepted draft tokens from MTP */
    uint64_t rollbacks;              /* Atomic commits with n_eff < M_pending */
    uint64_t loop_guard_truncations; /* Commits truncated by active Loop Guard */
    uint64_t spec_state_bytes;       /* Host RAM bytes pre-allocated for spec/MTP/trace */
    uint64_t spec_vram_bytes;        /* GPU VRAM bytes pre-allocated for spec/MTP/trace */
} sph_spec_stats_v12b_t;

SPH_STATIC_ASSERT(offsetof(sph_spec_stats_v12b_t, struct_size) == 0U,
                  "sph_spec_stats_v12b_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_spec_stats_v12b_t, accepted_tokens) == 24U,
                  "sph_spec_stats_v12b_t.accepted_tokens must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_spec_stats_v12b_t, spec_vram_bytes) == 104U,
                  "sph_spec_stats_v12b_t.spec_vram_bytes must be at offset 104");
SPH_STATIC_ASSERT(sizeof(sph_spec_stats_v12b_t) == 112U,
                  "sph_spec_stats_v12b_t must be 112 bytes");

void sph_spec_session_options_v12b_init(sph_spec_session_options_v12b_t* opts);
void sph_spec_draft_result_v12b_init(sph_spec_draft_result_v12b_t* res);
void sph_spec_step_result_v12b_init(sph_spec_step_result_v12b_t* res);
void sph_spec_stats_v12b_init(sph_spec_stats_v12b_t* stats);

/*
 * Creates a session with upfront GPU offload planning (`D-19`) and speculative
 * pre-allocation (`D-20`) strictly BEFORE returning (`0` hot-path allocations).
 * `gpu_opts == NULL` selects v1.2 GPU defaults; `spec_opts == NULL` disables
 * speculative mode (`K_max = 0`).
 */
sph_status_t sph_runtime_session_create_v12b(
    const sph_runtime_model_t*             model,
    const sph_session_config_t*            config,
    const sph_gpu_session_options_v12_t*   gpu_opts,
    const sph_spec_session_options_v12b_t* spec_opts,
    sph_runtime_session_t**                out_session,
    sph_error_t*                           out_err);

/* Proposes up to `max_drafts` (`0` -> `K_max`) draft tokens (Sphota v2 -> MTP). */
sph_status_t sph_runtime_draft_next_v12b(
    sph_runtime_session_t*        session,
    uint32_t                      anchor_token_id,
    uint32_t                      max_drafts,
    sph_spec_draft_result_v12b_t* out_draft,
    sph_error_t*                  out_err);

/* Reads the pre-allocated sparse draft distribution `q_supp[draft_idx]` (0 allocs). */
sph_status_t sph_runtime_spec_get_draft_support_v12b(
    const sph_runtime_session_t* session,
    uint32_t                     draft_idx,
    uint32_t*                    out_token_ids,
    float*                       out_probs,
    uint32_t                     cap,
    uint32_t*                    out_len,
    sph_error_t*                 out_err);

/* Enters pending-verify state (`M_pending = num_verify`) and writes `[num_verify, V]` logits. */
sph_status_t sph_runtime_spec_verify_v12b(
    sph_runtime_session_t* session,
    const uint32_t*        verify_tokens,
    uint32_t               num_verify,
    float*                 out_logits,
    uint64_t               logits_cap,
    sph_error_t*           out_err);

/*
 * Atomically commits `0 <= n_accept <= M_pending` tokens (with exact rollback
 * of KV/GDN/conv1d/RoPE and commit-only updates to Sphota/MTP KV/seen_gen/Loop Guard).
 * `out_effective_accept` is mandatory non-NULL when `guard_mode == ACTIVE && n_accept > 1`.
 */
sph_status_t sph_runtime_session_commit_v12b(
    sph_runtime_session_t*        session,
    uint32_t                      n_accept,
    const uint32_t*               committed_ids,
    uint32_t*                     out_effective_accept,
    sph_loop_guard_step_result_t* out_guard,
    sph_error_t*                  out_err);

/* High-level speculative step: draft -> verify -> exact T==0 / T>0 Leviathan-Chen -> commit. */
sph_status_t sph_runtime_generate_spec_step_v12b(
    sph_runtime_session_t*        session,
    uint32_t                      anchor_token_id,
    sph_spec_step_result_v12b_t*  out_step,
    sph_loop_guard_step_result_t* out_guard,
    sph_error_t*                  out_err);

/* Queries speculative telemetry and pre-allocated state/VRAM footprints. */
sph_status_t sph_runtime_get_spec_stats_v12b(
    const sph_runtime_session_t* session,
    sph_spec_stats_v12b_t*       out_stats);

/* -------------------------------------------------------------------------- */
/* Phase P3b (`v1.2c` Long-Context, Live Split-Q4 KV, CAT(0) 1-Pole & M103)   */
/* Strictly additive fixed-width C11 ABI (`D-21`). Zero edits to frozen       */
/* v1.0.1 / v1.1 / v1.2a / v1.2b structures.                                  */
/* -------------------------------------------------------------------------- */

#define SPH_RUNTIME_LONGCTX_V12C_ABI_VERSION 1U

/* KV codec selectors — numerically aligned with sph_moe_kv.h (no circular #include) */
#define SPH_V12C_KV_CODEC_FP32          0U
#define SPH_V12C_KV_CODEC_FP16          1U
#define SPH_V12C_KV_CODEC_Q8_SYM        2U
#define SPH_V12C_KV_CODEC_SPLIT_Q4_ROPE 3U
#define SPH_V12C_KV_CODEC_Q4_NOPE       4U

/* RoPE slice placement inside K head */
#define SPH_V12C_ROPE_LAYOUT_AUTO       0U /* PREFIX for Qwen3.5/dense_decoder; SUFFIX for MLA */
#define SPH_V12C_ROPE_LAYOUT_PREFIX     1U /* [0 .. layer_rotary_dim) >=8b RoPE | [layer_rotary_dim .. hd) NoPE */
#define SPH_V12C_ROPE_LAYOUT_SUFFIX     2U /* [0 .. layer_nope_dim) NoPE | [layer_nope_dim .. hd) >=8b RoPE */

/* Sparse attention index kind */
#define SPH_V12C_SPARSE_NONE            0U /* Exact dense causal attention */
#define SPH_V12C_SPARSE_QSA             1U /* Group-of-G max-dot QSA index */
#define SPH_V12C_SPARSE_CAT0_CONE       2U /* Stage E spherical barycenter + dispersion cone */
#define SPH_V12C_SPARSE_CAT0_POLE_H     3U /* Cached Poincare-ball Einstein 1-Pole m_H in Q8_SYM (G=64, PINNED) */

/* Sparse policy mode (`D-12` strict separation) */
#define SPH_V12C_SPARSE_MODE_PINNED        0U /* sink + top_B + local_tokens (>= 1) + t in S(t) */
#define SPH_V12C_SPARSE_MODE_STRICT_HF_QSA 1U /* Strict HF/QSA: sink=0, local=0 (QSA/CAT0_CONE only!) */

/* Prefill acceleration mode */
#define SPH_V12C_PREFILL_EXACT          0U /* Exact dense/sparse prefill (+ M103 when legal) */
#define SPH_V12C_PREFILL_PROTOFOLD      1U /* Opt-in Z3_Quiet causal seam-locked 1-NN upper-MLP (CPU / GPU_RAM tail) */

/* Option bitflags (unknown bits -> SPH_ERR_INVALID_ARGUMENT) */
#define SPH_V12C_OPT_NONE               0U
#define SPH_V12C_OPT_DISABLE_M103       (1U << 0)
#define SPH_V12C_OPT_PREFILL_QPOOL4     (1U << 1)
#define SPH_V12C_OPT_DISABLE_KV_FWHT64  (1U << 2)
#define SPH_V12C_OPT_DISABLE_VR_CALIB   (1U << 3)
#define SPH_V12C_OPT_VALID_MASK         (SPH_V12C_OPT_DISABLE_M103 |      \
                                         SPH_V12C_OPT_PREFILL_QPOOL4 |    \
                                         SPH_V12C_OPT_DISABLE_KV_FWHT64 | \
                                         SPH_V12C_OPT_DISABLE_VR_CALIB)

typedef struct sph_session_config_v12c {
    uint32_t struct_size;               /* offset   0: == 104U */
    uint32_t version;                   /* offset   4: == 1U */
    uint32_t kv_k_codec;                /* offset   8: 0..4 (init: FP32 = 0U) */
    uint32_t kv_v_codec;                /* offset  12: 0|1|2|4 (init: FP32 = 0U; 3 forbidden) */
    uint32_t kv_rope_codec;             /* offset  16: 0|1|2 (init: FP16 = 1U) */
    uint32_t kv_rope_layout;            /* offset  20: 0..2 (init: AUTO = 0U) */
    uint32_t kv_group_size;             /* offset  24: 0 (=64), 32, or 64 (init: 64U) */
    uint32_t kv_vr_calib_tokens;        /* offset  28: 0 (=64) or [1..4096] (init: 64U) */
    uint32_t sparse_kind;               /* offset  32: 0..3 (init: NONE = 0U) */
    uint32_t sparse_mode;               /* offset  36: 0..1 (init: PINNED = 0U) */
    uint32_t sparse_group_size;         /* offset  40: 0=auto; 64 for POLE_H; [1..256] for QSA/CONE (init: 0U) */
    uint32_t sparse_sink_tokens;        /* offset  44: init: 64U (0U mandatory in STRICT_HF_QSA) */
    uint32_t sparse_local_tokens;       /* offset  48: init: 256U (>=1U in PINNED; 0U in STRICT_HF_QSA) */
    uint32_t sparse_topk_tokens;        /* offset  52: init: 1024U (>=1U in STRICT_HF_QSA) */
    uint32_t sparse_active_on_prefill;  /* offset  56: 0U or 1U (init: 0U) */
    uint32_t sparse_active_on_decode;   /* offset  60: 0U or 1U (init: 0U) */
    float    cat0_cone_weight;          /* offset  64: >= 0.0f finite (init: 0.25f) */
    float    cat0_rmax;                 /* offset  68: in (0.0f, 0.995f] finite (init: 0.96f) */
    uint32_t prefill_chunk_cap;         /* offset  72: 0U (=auto) or [1U..4096U] (init: 0U) */
    uint32_t prefill_mode;              /* offset  76: 0..1 (init: EXACT = 0U) */
    uint32_t protofold_sink_guard;      /* offset  80: >= 16U when PROTOFOLD (init: 16U) */
    uint32_t protofold_tail_guard;      /* offset  84: >= 64U when PROTOFOLD (init: 64U) */
    float    protofold_min_cos;         /* offset  88: in [0.85f, 1.0f] finite (init: 0.94f) */
    float    protofold_min_keep_frac;   /* offset  92: in (0.0f, 1.0f] finite (init: 0.45f) */
    uint32_t flags;                     /* offset  96: SPH_V12C_OPT_* (init: 0U) */
    uint32_t reserved0;                 /* offset 100: MUST be 0U */
} sph_session_config_v12c_t;

SPH_STATIC_ASSERT(offsetof(sph_session_config_v12c_t, struct_size) == 0U,
                  "sph_session_config_v12c_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_session_config_v12c_t, version) == 4U,
                  "sph_session_config_v12c_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_session_config_v12c_t, flags) == 96U,
                  "sph_session_config_v12c_t.flags must be at offset 96");
SPH_STATIC_ASSERT(sizeof(sph_session_config_v12c_t) == 104U,
                  "sph_session_config_v12c_t must be 104 bytes");

typedef struct sph_executed_policy_v12c {
    uint32_t struct_size;                /* offset   0: == 184U */
    uint32_t version;                    /* offset   4: == 1U */
    uint32_t effective_kv_k_codec;       /* offset   8 */
    uint32_t effective_kv_v_codec;       /* offset  12 */
    uint32_t effective_kv_rope_codec;    /* offset  16 */
    uint32_t effective_kv_rope_layout;   /* offset  20: PREFIX=1 | SUFFIX=2 | 0 */
    uint32_t kv_fwht64_active;           /* offset  24: 0U or 1U */
    uint32_t vr_calib_locked;            /* offset  28: 0U or 1U */
    float    vr_raw;                     /* offset  32: mean raw vr across calibrated layers (init: 1.0f) */
    float    vr_corrected;               /* offset  36: mean corrected vr (init: 1.0f) */
    float    attn_scale_mul;             /* offset  40: mean applied alpha_corr (init: 1.0f) */
    uint32_t sparse_kind;                /* offset  44 */
    uint32_t sparse_mode;                /* offset  48 */
    uint32_t sparse_group_size;          /* offset  52 */
    uint32_t sparse_sink_tokens;         /* offset  56 */
    uint32_t sparse_local_tokens;        /* offset  60 */
    uint32_t sparse_topk_tokens;         /* offset  64 */
    uint32_t sparse_active_on_prefill;   /* offset  68 */
    uint32_t sparse_active_on_decode;    /* offset  72 */
    uint32_t prefill_qpool4_active;      /* offset  76 */
    uint32_t last_t_in_S;                /* offset  80 (init: 1U) */
    uint32_t last_local_window_complete; /* offset  84 (init: 1U) */
    float    last_coverage_ratio;        /* offset  88 (init: 1.0f) */
    float    last_sink_fraction;         /* offset  92 (init: 0.0f) */
    float    last_middle_fraction;       /* offset  96 (init: 0.0f) */
    float    last_local_fraction;        /* offset 100 (init: 1.0f) */
    float    last_discarded_mass;        /* offset 104 (init: 0.0f) */
    uint32_t cat0_pole_blocks_ready;     /* offset 108 */
    uint32_t prefill_chunk_cap;          /* offset 112 */
    uint32_t prefill_mode;               /* offset 116 */
    uint32_t m103_active;                /* offset 120: 1U if M103 fired at least once */
    uint32_t protofold_active;           /* offset 124: 1U iff CPU/GPU_RAM-tail ProtoFold eligible & enabled */
    uint64_t m103_pruned_tokens;         /* offset 128 */
    uint64_t protofold_folded_tokens;    /* offset 136 */
    uint64_t protofold_total_mlp_tokens; /* offset 144 */
    uint64_t kv_bytes_compressed;        /* offset 152 */
    uint64_t kv_bytes_fp32_baseline;     /* offset 160 */
    uint64_t sparse_index_bytes;         /* offset 168 */
    uint64_t protofold_scratch_bytes;    /* offset 176 */
} sph_executed_policy_v12c_t;

SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, struct_size) == 0U,
                  "sph_executed_policy_v12c_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, version) == 4U,
                  "sph_executed_policy_v12c_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, last_sink_fraction) == 92U,
                  "sph_executed_policy_v12c_t.last_sink_fraction must be at offset 92");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, protofold_active) == 124U,
                  "sph_executed_policy_v12c_t.protofold_active must be at offset 124");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, m103_pruned_tokens) == 128U,
                  "sph_executed_policy_v12c_t.m103_pruned_tokens must be at offset 128");
SPH_STATIC_ASSERT(offsetof(sph_executed_policy_v12c_t, protofold_scratch_bytes) == 176U,
                  "sph_executed_policy_v12c_t.protofold_scratch_bytes must be at offset 176");
SPH_STATIC_ASSERT(sizeof(sph_executed_policy_v12c_t) == 184U,
                  "sph_executed_policy_v12c_t must be 184 bytes");

void sph_session_config_v12c_init(sph_session_config_v12c_t* cfg);
void sph_executed_policy_v12c_init(sph_executed_policy_v12c_t* policy);

/*
 * Creates a session with upfront GPU residency (`D-19`), speculative (`D-20`),
 * and long-context `v12c` KV / sparse / prefill pre-allocation (`D-21`) strictly
 * BEFORE returning (`0` hot-path allocations, unified `D-07` pre-flight budgets).
 * `v12c_cfg == NULL` preserves 100% legacy `v12b` semantics (`FP32` KV, dense
 * attention, `M103` disabled).
 */
sph_status_t sph_runtime_session_create_v12c(
    const sph_runtime_model_t*             model,
    const sph_session_config_t*            config,
    const sph_gpu_session_options_v12_t*   gpu_opts,
    const sph_spec_session_options_v12b_t* spec_opts,
    const sph_session_config_v12c_t*       v12c_cfg,
    sph_runtime_session_t**                out_session,
    sph_error_t*                           out_err);

/* Queries executed `v12c` KV / sparse / prefill policy & telemetry on ANY valid session. */
sph_status_t sph_runtime_get_executed_policy_v12c(
    const sph_runtime_session_t* session,
    sph_executed_policy_v12c_t*  out_policy);

/* ========================================================================== */
/* Phase P4 (`v1.3`): NVMe MoE Streaming & Zero-Bounce VRAM ABI (`D-22`)      */
/* ========================================================================== */

#define SPH_RUNTIME_MOE_V13_ABI_VERSION 1U

/* Memory residency tiers (`requested_tier` / `active_tier`) */
#define SPH_V13_TIER_FULL        0U
#define SPH_V13_TIER_GPU_RAM     1U
#define SPH_V13_TIER_GPU_RAM_SSD 2U

/* Capsule prefetch modes */
#define SPH_V13_PREFETCH_NONE       0U
#define SPH_V13_PREFETCH_BATCH      1U
#define SPH_V13_PREFETCH_ASYNC_RING 2U

/* Bitflags for `sph_moe_stream_options_v13_t.flags` (valid mask = 0x0FU) */
#define SPH_V13_MOE_OPT_NONE                0U
#define SPH_V13_MOE_OPT_REQUIRE_DIRECT_IO   (1U << 0)
#define SPH_V13_MOE_OPT_DISABLE_DIRECT_IO   (1U << 1)
#define SPH_V13_MOE_OPT_DISABLE_ZERO_BOUNCE (1U << 2)
#define SPH_V13_MOE_OPT_REQUIRE_ZERO_BOUNCE (1U << 3)

/* Additive P4 (`v1.3`) MoE streaming options (`64 B`, strictly fixed-width, 0 hidden pad). */
typedef struct sph_moe_stream_options_v13 {
    uint32_t struct_size;            /* offset  0 */
    uint32_t version;                /* offset  4 */
    uint32_t requested_tier;         /* offset  8 */
    uint32_t auto_downgrade;         /* offset 12 */
    uint32_t resident_capsule_slots; /* offset 16 */
    uint32_t prefetch_mode;          /* offset 20 */
    uint32_t prefetch_ring_depth;    /* offset 24 */
    uint32_t io_worker_threads;      /* offset 28 */
    uint32_t flags;                  /* offset 32 */
    uint32_t reserved0;              /* offset 36 (must be 0U) */
    uint64_t vram_budget_bytes;      /* offset 40 */
    uint64_t ram_budget_bytes;       /* offset 48 */
    uint64_t reserved1;              /* offset 56 (must be 0ULL) */
} sph_moe_stream_options_v13_t;

SPH_STATIC_ASSERT(offsetof(sph_moe_stream_options_v13_t, struct_size) == 0U,
                  "sph_moe_stream_options_v13_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_options_v13_t, version) == 4U,
                  "sph_moe_stream_options_v13_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_options_v13_t, vram_budget_bytes) == 40U,
                  "sph_moe_stream_options_v13_t.vram_budget_bytes must be at offset 40");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_options_v13_t, reserved1) == 56U,
                  "sph_moe_stream_options_v13_t.reserved1 must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_moe_stream_options_v13_t) == 64U,
                  "sph_moe_stream_options_v13_t must be 64 bytes");

/* Additive P4 (`v1.3`) MoE streaming telemetry (`152 B`, strictly fixed-width, 0 hidden pad). */
typedef struct sph_moe_stream_telemetry_v13 {
    uint32_t struct_size;             /* offset   0 */
    uint32_t version;                 /* offset   4 */
    uint32_t moe_active;              /* offset   8 */
    uint32_t active_tier;             /* offset  12 */
    uint32_t downgraded;              /* offset  16 */
    uint32_t direct_io_active;        /* offset  20 */
    uint32_t zero_bounce_vram_active; /* offset  24 */
    uint32_t prefetch_mode;           /* offset  28 */
    uint32_t io_worker_threads;       /* offset  32 */
    uint32_t prefetch_ring_depth;     /* offset  36 */
    uint32_t num_moe_layers;          /* offset  40 */
    uint32_t num_experts;             /* offset  44 */
    uint32_t top_k;                   /* offset  48 */
    uint32_t vram_capsule_slots;      /* offset  52 */
    uint32_t ram_capsule_slots;       /* offset  56 */
    uint32_t resident_capsule_slots;  /* offset  60 */
    uint64_t capsule_bytes;           /* offset  64 */
    uint64_t vram_capsule_pool_bytes; /* offset  72 */
    uint64_t ram_capsule_pool_bytes;  /* offset  80 */
    uint64_t hot_core_vram_bytes;     /* offset  88 */
    uint64_t cache_hits;              /* offset  96 */
    uint64_t cache_misses;            /* offset 104 */
    uint64_t prefetch_issued;         /* offset 112 */
    uint64_t prefetch_hits;           /* offset 120 */
    uint64_t prefetch_stalls;         /* offset 128 */
    uint64_t disk_reads;              /* offset 136 */
    uint64_t bytes_read_from_disk;    /* offset 144 */
} sph_moe_stream_telemetry_v13_t;

SPH_STATIC_ASSERT(offsetof(sph_moe_stream_telemetry_v13_t, struct_size) == 0U,
                  "sph_moe_stream_telemetry_v13_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_telemetry_v13_t, version) == 4U,
                  "sph_moe_stream_telemetry_v13_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_telemetry_v13_t, capsule_bytes) == 64U,
                  "sph_moe_stream_telemetry_v13_t.capsule_bytes must be at offset 64");
SPH_STATIC_ASSERT(offsetof(sph_moe_stream_telemetry_v13_t, bytes_read_from_disk) == 144U,
                  "sph_moe_stream_telemetry_v13_t.bytes_read_from_disk must be at offset 144");
SPH_STATIC_ASSERT(sizeof(sph_moe_stream_telemetry_v13_t) == 152U,
                  "sph_moe_stream_telemetry_v13_t must be 152 bytes");

void sph_moe_stream_options_v13_init(sph_moe_stream_options_v13_t* opts);
void sph_moe_stream_telemetry_v13_init(sph_moe_stream_telemetry_v13_t* telemetry);

/*
 * Creates a session with upfront GPU residency (`D-19`), speculative (`D-20`),
 * long-context `v12c` (`D-21`), and NVMe MoE capsule streaming (`D-22`).
 * On MoE models, `moe_opts == NULL` applies `sph_moe_stream_options_v13_init` defaults.
 * On non-MoE models, `moe_opts == NULL` or default options act as a no-op (`moe_active = 0U`).
 */
sph_status_t sph_runtime_session_create_v13(
    const sph_runtime_model_t*             model,
    const sph_session_config_t*            config,
    const sph_gpu_session_options_v12_t*   gpu_opts,
    const sph_spec_session_options_v12b_t* spec_opts,
    const sph_session_config_v12c_t*       v12c_cfg,
    const sph_moe_stream_options_v13_t*    moe_opts,
    sph_runtime_session_t**                out_session,
    sph_error_t*                           out_err);

/* Queries executed `v13` MoE streaming configuration & counters on ANY valid session. */
sph_status_t sph_runtime_get_moe_telemetry_v13(
    const sph_runtime_session_t*    session,
    sph_moe_stream_telemetry_v13_t* out_telemetry);

/* ========================================================================== */
/* Phase P5a (`v1.4a`): Unified ASR Runtime, Asset Query & Transcribe (`D-23`)*/
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `uint64_t`, `float`,    */
/* `uint8_t`, pointers; zero `size_t`, `enum`, `bool`, `long`, or hidden      */
/* padding under `-Wpadded`). Frozen `v1.0.1..v1.3` structs are unchanged.    */
/* ========================================================================== */

#define SPH_RUNTIME_ASR_V14_ABI_VERSION      1U
#define SPH_ASR_V14_MAX_BEAM                 8U
#define SPH_ASR_V14_MAX_TOPK                 8U
#define SPH_ASR_V14_MAX_TDT_DURATIONS        8U
#define SPH_ASR_V14_DEFAULT_MAX_SYMS_PER_STEP 10U
#define SPH_ASR_V14_MAX_SYMS_PER_STEP        32U

/* ASR model family IDs (`sph_asr_model_info_v14_t.asr_family`) */
#define SPH_ASR_FAMILY_NONE                  0U
#define SPH_ASR_FAMILY_COHERE_NANO           1U
#define SPH_ASR_FAMILY_WHISPER               2U
#define SPH_ASR_FAMILY_CONFORMER_RNNT        3U

/* ASR decoder head kinds (`sph_asr_model_info_v14_t.head_kind`) */
#define SPH_ASR_HEAD_NONE                    0U
#define SPH_ASR_HEAD_AED                     1U /* Encoder-Decoder autoregressive (Cohere, Whisper) */
#define SPH_ASR_HEAD_CTC                     2U /* Connectionist Temporal Classification */
#define SPH_ASR_HEAD_RNNT                    3U /* RNN-Transducer */
#define SPH_ASR_HEAD_TDT                     4U /* Token-and-Duration Transducer */

/* Informational flags (`sph_asr_model_info_v14_t.info_flags`) */
#define SPH_ASR_INFO_FLAG_NONE               0U
#define SPH_ASR_INFO_FLAG_HAS_EMBEDDED_VOCAB (1U << 0)
#define SPH_ASR_INFO_FLAG_USES_ROPE          (1U << 1)
#define SPH_ASR_INFO_FLAG_BLANK_AS_PAD       (1U << 2)

/* Decode option bitflags (`sph_asr_decode_options_v14_t.flags`, `D-23 [B-3]`, `D-27`, `v2.0-turbo`) */
#define SPH_V14_ASR_OPT_NONE                  0U
#define SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER  (1U << 0)
/* Bit 1 (`0x02U`) permanently reserved/rejected (`D-23 [B-3]`, frozen `test_p5a_asr_gate`) */
#define SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES (1U << 2) /* Explicit Whisper simple active-frames cutoff */
#define SPH_V14_ASR_OPT_CPU_FAST_Q8           (1U << 3) /* Explicit anchor-safe CPU D-16 fast_q8_act */
#define SPH_V14_ASR_OPT_WHISPER_PI0_FULL      (1U << 4) /* Full Whisper Pi_0 (active + 64 + top-96 tail + 48-group log-multiplicity) */
#define SPH_V14_ASR_OPT_TURBO_FP16            (1U << 5) /* GPU FP16 Tensor Core / Metal half8x8 + Split-KV + GPU subsampler + GPU argmax */
#define SPH_V14_ASR_OPT_VALID_MASK            (SPH_V14_ASR_OPT_UNLOAD_ENCODER_AFTER | \
                                               SPH_V14_ASR_OPT_WHISPER_ACTIVE_FRAMES | \
                                               SPH_V14_ASR_OPT_CPU_FAST_Q8 | \
                                               SPH_V14_ASR_OPT_WHISPER_PI0_FULL | \
                                               SPH_V14_ASR_OPT_TURBO_FP16)

/* Additive P5a (`v1.4a`) ASR model descriptor (`96 B`, strictly fixed-width, 0 hidden pad). */
typedef struct sph_asr_model_info_v14 {
    uint32_t struct_size;        /* offset  0: == 96U */
    uint32_t version;            /* offset  4: == 1U */
    uint32_t asr_family;         /* offset  8: SPH_ASR_FAMILY_* (0U on non-ASR models) */
    uint32_t head_kind;          /* offset 12: SPH_ASR_HEAD_* */
    uint32_t sample_rate_hz;     /* offset 16: 16000U */
    uint32_t n_mels;             /* offset 20: 80U or 128U */
    uint32_t n_fft;              /* offset 24: 400U or 512U */
    uint32_t hop_length;         /* offset 28: 160U */
    uint32_t subsampling_factor; /* offset 32: 2U (Whisper), 4U or 8U (Conformer/Cohere) */
    uint32_t max_audio_frames;   /* offset 36: max post-subsampling encoder frames */
    uint32_t max_text_ctx;       /* offset 40: max decoder text positions (448 Whisper, 512 Cohere, 0 CTC) */
    uint32_t vocab_size;         /* offset 44: output vocab size (incl. blank for CTC/RNNT/TDT) */
    uint32_t enc_layers;         /* offset 48: encoder block count */
    uint32_t enc_hidden;         /* offset 52: encoder hidden width */
    uint32_t dec_layers;         /* offset 56: decoder layers or LSTM predictor layers */
    uint32_t dec_hidden;         /* offset 60: decoder or LSTM hidden width */
    uint32_t blank_token_id;     /* offset 64: blank ID for CTC/RNNT/TDT (UINT32_MAX if N/A) */
    uint32_t sot_token_id;       /* offset 68: default SOT / decoder_start ID (UINT32_MAX if N/A) */
    uint32_t eot_token_id;       /* offset 72: default EOT / EOS ID (UINT32_MAX if N/A) */
    uint32_t num_tdt_durations;  /* offset 76: number of TDT duration buckets (0..8) */
    uint8_t  tdt_durations[SPH_ASR_V14_MAX_TDT_DURATIONS]; /* offset 80..87: TDT frame skips */
    float    frame_shift_ms;     /* offset 88: encoder output frame shift in milliseconds */
    uint32_t info_flags;         /* offset 92: SPH_ASR_INFO_FLAG_* */
} sph_asr_model_info_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_model_info_v14_t, struct_size) == 0U,
                  "sph_asr_model_info_v14_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_model_info_v14_t, version) == 4U,
                  "sph_asr_model_info_v14_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_asr_model_info_v14_t, tdt_durations) == 80U,
                  "sph_asr_model_info_v14_t.tdt_durations must be at offset 80");
SPH_STATIC_ASSERT(offsetof(sph_asr_model_info_v14_t, info_flags) == 92U,
                  "sph_asr_model_info_v14_t.info_flags must be at offset 92");
SPH_STATIC_ASSERT(sizeof(sph_asr_model_info_v14_t) == 96U,
                  "sph_asr_model_info_v14_t must be 96 bytes");

/* Additive P5a (`v1.4a`) ASR decode options (`48 B`, strictly fixed-width, 0 hidden pad). */
typedef struct sph_asr_decode_options_v14 {
    uint32_t struct_size;          /* offset  0: == 48U */
    uint32_t version;              /* offset  4: == 1U */
    uint32_t beam_size;            /* offset  8: [1..8] (init: 1U; AED rejects >1U) */
    uint32_t max_output_tokens;    /* offset 12: 0U = default up to out_tokens_cap / max_dec_seq */
    uint32_t max_symbols_per_step; /* offset 16: 0U = default 10U, or [1..32] for RNNT/TDT */
    uint32_t topk_per_token;       /* offset 20: [0..8] top-k alternatives recorded per token */
    uint32_t flags;                /* offset 24: SPH_V14_ASR_OPT_* (valid mask = 0x0DU; bit 1 permanently reserved/rejected) */
    uint32_t suppress_blank;       /* offset 28: 0U or 1U */
    float    length_penalty;       /* offset 32: finite length bonus/penalty for beam search */
    float    blank_penalty;        /* offset 36: finite additive penalty to blank log-prob */
    uint32_t reserved0;            /* offset 40: MUST be 0U */
    uint32_t reserved1;            /* offset 44: MUST be 0U */
} sph_asr_decode_options_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_decode_options_v14_t, struct_size) == 0U,
                  "sph_asr_decode_options_v14_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_decode_options_v14_t, version) == 4U,
                  "sph_asr_decode_options_v14_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_asr_decode_options_v14_t, flags) == 24U,
                  "sph_asr_decode_options_v14_t.flags must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_asr_decode_options_v14_t, reserved1) == 44U,
                  "sph_asr_decode_options_v14_t.reserved1 must be at offset 44");
SPH_STATIC_ASSERT(sizeof(sph_asr_decode_options_v14_t) == 48U,
                  "sph_asr_decode_options_v14_t must be 48 bytes");

/* Additive P5a (`v1.4a`) emitted ASR token with alignment & top-k (`88 B`, 0 hidden pad). */
typedef struct sph_asr_token_v14 {
    uint32_t token_id;                             /* offset  0: emitted vocabulary ID */
    uint32_t frame_idx;                            /* offset  4: encoder frame index (0 for AED) */
    uint32_t duration_frames;                      /* offset  8: predicted/run duration in frames */
    uint32_t topk_count;                           /* offset 12: valid entries in topk arrays (0..8) */
    float    log_prob;                             /* offset 16: token log-probability */
    float    confidence;                           /* offset 20: probability exp(token_log_prob) in [0,1] */
    uint32_t topk_ids[SPH_ASR_V14_MAX_TOPK];       /* offset 24..55: top-k candidate token IDs */
    float    topk_logprobs[SPH_ASR_V14_MAX_TOPK];  /* offset 56..87: top-k candidate log-probs */
} sph_asr_token_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_token_v14_t, token_id) == 0U,
                  "sph_asr_token_v14_t.token_id must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_token_v14_t, log_prob) == 16U,
                  "sph_asr_token_v14_t.log_prob must be at offset 16");
SPH_STATIC_ASSERT(offsetof(sph_asr_token_v14_t, topk_ids) == 24U,
                  "sph_asr_token_v14_t.topk_ids must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_asr_token_v14_t, topk_logprobs) == 56U,
                  "sph_asr_token_v14_t.topk_logprobs must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_asr_token_v14_t) == 88U,
                  "sph_asr_token_v14_t must be 88 bytes");

/* Additive P5a (`v1.4a`) utterance transcription telemetry (`56 B`, 0 hidden pad). */
typedef struct sph_asr_result_v14 {
    uint32_t struct_size;        /* offset  0: == 56U */
    uint32_t version;            /* offset  4: == 1U */
    uint32_t asr_family;         /* offset  8: SPH_ASR_FAMILY_* */
    uint32_t head_kind;          /* offset 12: SPH_ASR_HEAD_* */
    uint32_t num_tokens;         /* offset 16: generated tokens written to out_tokens */
    uint32_t enc_frames;         /* offset 20: encoder output frame count */
    uint32_t truncated;          /* offset 24: 1U if stopped at token/ctx limit before EOT */
    uint32_t encoder_unloaded;   /* offset 28: 1U if encoder was unloaded after encoding */
    uint32_t gpu_encoder_active; /* offset 32: 1U if GPU v14 encoder executed */
    uint32_t gpu_decoder_active; /* offset 36: 1U if GPU v14 decoder executed */
    float    total_log_prob;     /* offset 40: sum of emitted token log-probabilities */
    float    audio_duration_sec; /* offset 44: num_samples / sample_rate_hz */
    float    encode_ms;          /* offset 48: audio front-end + encoder wall time (ms) */
    float    decode_ms;          /* offset 52: decoder / transducer search wall time (ms) */
} sph_asr_result_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_result_v14_t, struct_size) == 0U,
                  "sph_asr_result_v14_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_result_v14_t, version) == 4U,
                  "sph_asr_result_v14_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_asr_result_v14_t, gpu_encoder_active) == 32U,
                  "sph_asr_result_v14_t.gpu_encoder_active must be at offset 32");
SPH_STATIC_ASSERT(offsetof(sph_asr_result_v14_t, decode_ms) == 52U,
                  "sph_asr_result_v14_t.decode_ms must be at offset 52");
SPH_STATIC_ASSERT(sizeof(sph_asr_result_v14_t) == 56U,
                  "sph_asr_result_v14_t must be 56 bytes");

void sph_asr_model_info_v14_init(sph_asr_model_info_v14_t* info);
void sph_asr_decode_options_v14_init(sph_asr_decode_options_v14_t* opts);
void sph_asr_result_v14_init(sph_asr_result_v14_t* res);

/*
 * Populates ASR model metadata (`D-23 [B-4]`). Non-ASR models return `SPH_OK` with
 * zeroed struct (`asr_family == SPH_ASR_FAMILY_NONE`). Invalid args -> `SPH_ERR_INVALID_ARGUMENT`.
 */
sph_status_t sph_runtime_model_get_asr_info_v14(
    const sph_runtime_model_t* model,
    sph_asr_model_info_v14_t*  out_info);

/*
 * Zero-copy lookup of raw embedded asset bytes strictly from CBOR `SPH_SEC_MODEL_ASSETS (7)`
 * (`tstr -> bstr`) or `SPH3V30` `SPH_CODEC_RAW + SPH_DTYPE_RAW_U8` tensors (`D-23 [B-4]`).
 * Missing key returns `SPH_ERR_INVALID_ARGUMENT` with `*out_ptr = NULL`, `*out_nbytes = 0ULL`.
 * Returned pointer remains valid for the lifetime of `model`.
 */
sph_status_t sph_runtime_model_get_asset_bytes_v14(
    const sph_runtime_model_t* model,
    const char*                asset_key_utf8,
    const uint8_t**            out_ptr,
    uint64_t*                  out_nbytes,
    sph_error_t*               out_err);

/*
 * End-to-end zero-hot-alloc ASR transcription (`Cohere Nano`, `Whisper`, `Conformer-RNNT/CTC/TDT`).
 *   - Auto-resets per-utterance decoder state before running.
 *   - Non-ASR models -> `SPH_ERR_UNSUPPORTED_FEATURE`; unloaded encoder or `spec_m_pending > 0`
 *     -> `SPH_ERR_INVALID_ARGUMENT`; OOB prompt IDs -> `SPH_ERR_RANGE_OUT_OF_BOUNDS`.
 *   - AED (`Cohere`/`Whisper`): empty prompt defaults to `[sot_token_id]`; `beam_size > 1U`
 *     -> `SPH_ERR_UNSUPPORTED_FEATURE`; writes ONLY generated tokens (excluding prompt and EOT).
 *   - `CTC`/`RNNT`/`TDT`: rejects `num_prompt_tokens > 0U` (`SPH_ERR_INVALID_ARGUMENT`);
 *     supports `beam_size in [1..8]` and enforces TDT monotonicity `blank -> t += max(1, dur)`.
 */
sph_status_t sph_runtime_asr_transcribe_v14(
    sph_runtime_session_t*              session,
    const float*                        pcm_16khz,
    uint64_t                            num_samples,
    const uint32_t*                     prompt_token_ids,
    uint32_t                            num_prompt_tokens,
    const sph_asr_decode_options_v14_t* opts,
    sph_asr_token_v14_t*                out_tokens,
    uint32_t                            out_tokens_cap,
    sph_asr_result_v14_t*               out_result,
    sph_error_t*                        out_err);

/*
 * Strictly additive multi-clip ASR batch transcription ABI (`v2.2-batch`).
 * Zero edits to frozen `v1.0.1..v1.4a` structs or functions.
 */
#define SPH_ASR_BATCH_V14_ABI_VERSION    1U
#define SPH_V14_ASR_BATCH_OPT_NONE       0U
#define SPH_V14_ASR_BATCH_OPT_VALID_MASK 0U

typedef struct sph_asr_batch_options_v14 {
    uint32_t                     struct_size;    /* offset  0: == 72U */
    uint32_t                     version;        /* offset  4: == 1U */
    uint32_t                     enc_batch_size; /* offset  8: 0U = auto VRAM-aware */
    uint32_t                     dec_batch_size; /* offset 12: 0U = auto VRAM-aware */
    uint32_t                     flags;          /* offset 16: SPH_V14_ASR_BATCH_OPT_* */
    uint32_t                     reserved0;      /* offset 20: MUST be 0U */
    sph_asr_decode_options_v14_t decode_opts;    /* offset 24..71: 48 B */
} sph_asr_batch_options_v14_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_batch_options_v14_t, struct_size) == 0U,
                  "sph_asr_batch_options_v14_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_batch_options_v14_t, version) == 4U,
                  "sph_asr_batch_options_v14_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_asr_batch_options_v14_t, decode_opts) == 24U,
                  "sph_asr_batch_options_v14_t.decode_opts must be at offset 24");
SPH_STATIC_ASSERT(sizeof(sph_asr_batch_options_v14_t) == 72U,
                  "sph_asr_batch_options_v14_t must be 72 bytes");

void sph_asr_batch_options_v14_init(sph_asr_batch_options_v14_t* opts);

/*
 * Batched multi-clip ASR transcription (`num_clips == 0U` is an immediate `SPH_OK` no-op).
 *   - `pcm_ptrs[i]` / `num_samples_arr[i]` provide mono 16 kHz PCM for clip `i`.
 *   - `prompt_ptrs` / `prompt_lens` are optional (`NULL` -> default per-family prompt).
 *   - Clip `i` writes up to `per_clip_token_cap` emitted tokens at
 *     `out_tokens_flat + (uint64_t)i * per_clip_token_cap` and populates `out_results[i]`.
 *   - Uses packed variable-length GPU multi-clip batching on supported GPU ASR sessions,
 *     and falls back cleanly to sequential `sph_runtime_asr_transcribe_v14` otherwise.
 */
sph_status_t sph_runtime_asr_transcribe_batch_v14(
    sph_runtime_session_t*             session,
    const float* const*                pcm_ptrs,
    const uint64_t*                    num_samples_arr,
    const uint32_t* const*             prompt_ptrs,
    const uint32_t*                    prompt_lens,
    uint32_t                           num_clips,
    const sph_asr_batch_options_v14_t* batch_opts,
    sph_asr_token_v14_t*               out_tokens_flat,
    uint32_t                           per_clip_token_cap,
    sph_asr_result_v14_t*              out_results,
    sph_error_t*                       out_err);

/* ========================================================================== */
/* Phase P5b (`v1.4b`): First Mile Native Encoder, Continuous Embeddings &    */
/* Exact Prefix Checkpoints / KV-GDN Rollback (`D-24`)                        */
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `uint64_t`, `float`,    */
/* pointers; zero `size_t`, `enum`, `bool`, `long`, or hidden padding under   */
/* `-Wpadded`). Frozen `v1.0.1..v1.4a` structs above remain untouched.        */
/* ========================================================================== */

#define SPH_RUNTIME_V15_ABI_VERSION          1U
#define SPH_V15_ENC_MAX_BATCH_CAP            64U

#define SPH_ENC_FAMILY_NONE                  0U
#define SPH_ENC_FAMILY_PYANNOTE_SEG3         1U
#define SPH_ENC_FAMILY_REDIMNET2_PLUS        2U
#define SPH_ENC_FAMILY_TIGER_SPEECH          3U

#define SPH_ENC_INPUT_NONE                   0U
#define SPH_ENC_INPUT_PCM_F32                1U
#define SPH_ENC_INPUT_FEATURES_F32           2U
#define SPH_ENC_INPUT_TOKEN_IDS_U32          3U

#define SPH_ENC_OUT_LAYOUT_NONE              0U
#define SPH_ENC_OUT_LAYOUT_BTD               1U /* [B, out_time_stride, output_dim] */
#define SPH_ENC_OUT_LAYOUT_BD                2U /* [B, output_dim] (out_lengths[b] == 1) */
#define SPH_ENC_OUT_LAYOUT_BDT               3U /* [B, output_dim, out_time_stride] (planar sources) */

#define SPH_ENC_INFO_FLAG_NONE               0U
#define SPH_ENC_INFO_FLAG_HAS_MODEL_ASSETS   (1U << 0)
#define SPH_ENC_INFO_FLAG_SUPPORTS_GPU_V15   (1U << 1)

#define SPH_V15_ENC_OPT_NONE                 0U
#define SPH_V15_ENC_OPT_L2_NORMALIZE         (1U << 0) /* Valid ONLY on SPH_ENC_OUT_LAYOUT_BD */
#define SPH_V15_ENC_OPT_UNLOAD_AFTER         (1U << 1) /* Release session GPU/encoder buffers after run */
#define SPH_V15_ENC_OPT_VALID_MASK           (SPH_V15_ENC_OPT_L2_NORMALIZE | SPH_V15_ENC_OPT_UNLOAD_AFTER)

#define SPH_V15_SESS_OPT_NONE                0U
#define SPH_V15_SESS_OPT_PREFIX_CHECKPOINT   (1U << 0) /* Pre-allocate 1 exact prefix checkpoint slot */
#define SPH_V15_SESS_OPT_VALID_MASK          SPH_V15_SESS_OPT_PREFIX_CHECKPOINT

/* Additive `v15` session options (`48 B`, 0 padding) */
typedef struct sph_session_config_v15 {
    uint32_t struct_size;   /* offset  0: == 48U */
    uint32_t version;       /* offset  4: == 1U */
    uint32_t flags;         /* offset  8: SPH_V15_SESS_OPT_* (valid mask = 0x01U) */
    uint32_t max_batch;     /* offset 12: 0U -> 1U, or [1..64] for Encoder sessions */
    uint32_t max_input_len; /* offset 16: 0U -> model default_max_input_len */
    uint32_t reserved0;     /* offset 20: MUST be 0U */
    uint64_t reserved1;     /* offset 24: MUST be 0ULL */
    uint64_t reserved2;     /* offset 32: MUST be 0ULL */
    uint64_t reserved3;     /* offset 40: MUST be 0ULL */
} sph_session_config_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_session_config_v15_t, struct_size) == 0U,
                  "sph_session_config_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_session_config_v15_t, version) == 4U,
                  "sph_session_config_v15_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_session_config_v15_t, reserved1) == 24U,
                  "sph_session_config_v15_t.reserved1 must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_session_config_v15_t, reserved3) == 40U,
                  "sph_session_config_v15_t.reserved3 must be at offset 40");
SPH_STATIC_ASSERT(sizeof(sph_session_config_v15_t) == 48U,
                  "sph_session_config_v15_t must be 48 bytes");

/* Additive `v15` Encoder model descriptor (`72 B`, 0 padding) */
typedef struct sph_encoder_model_info_v15 {
    uint32_t struct_size;            /* offset  0: == 72U */
    uint32_t version;                /* offset  4: == 1U */
    uint32_t encoder_family;         /* offset  8: SPH_ENC_FAMILY_* (0U on non-encoder models) */
    uint32_t input_kind;             /* offset 12: SPH_ENC_INPUT_* */
    uint32_t output_layout;          /* offset 16: SPH_ENC_OUT_LAYOUT_* */
    uint32_t sample_rate_hz;         /* offset 20: 16000U for audio models */
    uint32_t input_dim;              /* offset 24: 1U for mono PCM */
    uint32_t output_dim;             /* offset 28: 7U / 192U / 2U */
    uint32_t min_input_len;          /* offset 32: 991U / 720U / 321U */
    uint32_t default_max_input_len;  /* offset 36: 160000U */
    uint32_t num_layers;             /* offset 40: 4U / 6U / 8U */
    uint32_t num_classes_or_sources; /* offset 44: 7U / 0U / 2U */
    uint32_t dsp_n_fft;              /* offset 48: 0U / 512U / 640U */
    uint32_t dsp_hop_length;         /* offset 52: 270U / 160U / 160U */
    float    frame_shift_ms;         /* offset 56 */
    uint32_t info_flags;             /* offset 60: SPH_ENC_INFO_FLAG_* */
    uint64_t reserved0;              /* offset 64: 0ULL */
} sph_encoder_model_info_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_encoder_model_info_v15_t, struct_size) == 0U,
                  "sph_encoder_model_info_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_encoder_model_info_v15_t, version) == 4U,
                  "sph_encoder_model_info_v15_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_encoder_model_info_v15_t, info_flags) == 60U,
                  "sph_encoder_model_info_v15_t.info_flags must be at offset 60");
SPH_STATIC_ASSERT(offsetof(sph_encoder_model_info_v15_t, reserved0) == 64U,
                  "sph_encoder_model_info_v15_t.reserved0 must be at offset 64");
SPH_STATIC_ASSERT(sizeof(sph_encoder_model_info_v15_t) == 72U,
                  "sph_encoder_model_info_v15_t must be 72 bytes");

/* Additive `v15` Encoder run options (`32 B`, 0 padding) */
typedef struct sph_encoder_run_options_v15 {
    uint32_t struct_size; /* offset  0: == 32U */
    uint32_t version;     /* offset  4: == 1U */
    uint32_t flags;       /* offset  8: SPH_V15_ENC_OPT_* (valid mask = 0x03U) */
    uint32_t reserved0;   /* offset 12: MUST be 0U */
    uint64_t reserved1;   /* offset 16: MUST be 0ULL */
    uint64_t reserved2;   /* offset 24: MUST be 0ULL */
} sph_encoder_run_options_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_encoder_run_options_v15_t, struct_size) == 0U,
                  "sph_encoder_run_options_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_encoder_run_options_v15_t, reserved1) == 16U,
                  "sph_encoder_run_options_v15_t.reserved1 must be at offset 16");
SPH_STATIC_ASSERT(sizeof(sph_encoder_run_options_v15_t) == 32U,
                  "sph_encoder_run_options_v15_t must be 32 bytes");

/* Additive `v15` Encoder run telemetry (`56 B`, 0 padding) */
typedef struct sph_encoder_run_result_v15 {
    uint32_t struct_size;        /* offset  0: == 56U */
    uint32_t version;            /* offset  4: == 1U */
    uint32_t encoder_family;     /* offset  8 */
    uint32_t output_layout;      /* offset 12 */
    uint32_t batch_size;         /* offset 16 */
    uint32_t output_dim;         /* offset 20 */
    uint32_t max_out_len;        /* offset 24 */
    uint32_t gpu_active;         /* offset 28 */
    uint32_t encoder_unloaded;   /* offset 32 */
    uint32_t reserved0;          /* offset 36: 0U */
    float    frontend_ms;        /* offset 40 */
    float    compute_ms;         /* offset 44 */
    uint64_t scratch_bytes_used; /* offset 48 */
} sph_encoder_run_result_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_encoder_run_result_v15_t, struct_size) == 0U,
                  "sph_encoder_run_result_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_encoder_run_result_v15_t, scratch_bytes_used) == 48U,
                  "sph_encoder_run_result_v15_t.scratch_bytes_used must be at offset 48");
SPH_STATIC_ASSERT(sizeof(sph_encoder_run_result_v15_t) == 56U,
                  "sph_encoder_run_result_v15_t must be 56 bytes");

/* Additive `v15` prefix checkpoint telemetry (`40 B`, 0 padding) */
typedef struct sph_prefix_checkpoint_info_v15 {
    uint32_t struct_size;           /* offset  0: == 40U */
    uint32_t version;               /* offset  4: == 1U */
    uint32_t checkpoint_enabled;    /* offset  8 */
    uint32_t checkpoint_valid;      /* offset 12 */
    uint32_t checkpoint_pos;        /* offset 16 */
    uint32_t current_seq_pos;       /* offset 20 */
    uint64_t checkpoint_host_bytes; /* offset 24 */
    uint64_t checkpoint_vram_bytes; /* offset 32 */
} sph_prefix_checkpoint_info_v15_t;

SPH_STATIC_ASSERT(offsetof(sph_prefix_checkpoint_info_v15_t, struct_size) == 0U,
                  "sph_prefix_checkpoint_info_v15_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_prefix_checkpoint_info_v15_t, checkpoint_host_bytes) == 24U,
                  "sph_prefix_checkpoint_info_v15_t.checkpoint_host_bytes must be at offset 24");
SPH_STATIC_ASSERT(offsetof(sph_prefix_checkpoint_info_v15_t, checkpoint_vram_bytes) == 32U,
                  "sph_prefix_checkpoint_info_v15_t.checkpoint_vram_bytes must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_prefix_checkpoint_info_v15_t) == 40U,
                  "sph_prefix_checkpoint_info_v15_t must be 40 bytes");

void sph_session_config_v15_init(sph_session_config_v15_t* cfg);
void sph_encoder_model_info_v15_init(sph_encoder_model_info_v15_t* info);
void sph_encoder_run_options_v15_init(sph_encoder_run_options_v15_t* opts);
void sph_encoder_run_result_v15_init(sph_encoder_run_result_v15_t* res);
void sph_prefix_checkpoint_info_v15_init(sph_prefix_checkpoint_info_v15_t* info);

sph_status_t sph_runtime_session_create_v15(
    const sph_runtime_model_t*             model,
    const sph_session_config_t*            config,
    const sph_gpu_session_options_v12_t*   gpu_opts,
    const sph_spec_session_options_v12b_t* spec_opts,
    const sph_session_config_v12c_t*       v12c_cfg,
    const sph_moe_stream_options_v13_t*    moe_opts,
    const sph_session_config_v15_t*        v15_cfg,
    sph_runtime_session_t**                out_session,
    sph_error_t*                           out_err);

sph_status_t sph_runtime_model_get_encoder_info_v15(
    const sph_runtime_model_t*    model,
    sph_encoder_model_info_v15_t* out_info);

sph_status_t sph_runtime_encoder_query_output_len_v15(
    const sph_runtime_model_t* model,
    uint32_t                   in_len,
    uint32_t*                  out_len);

sph_status_t sph_runtime_encoder_run_v15(
    sph_runtime_session_t*               session,
    const void*                          input_data,
    uint32_t                             batch_size,
    const uint32_t*                      in_lengths,
    uint32_t                             in_time_stride,
    const sph_encoder_run_options_v15_t* opts,
    float*                               out_data,
    uint64_t                             out_data_cap_floats,
    uint32_t                             out_time_stride,
    uint32_t*                            out_lengths,
    sph_encoder_run_result_v15_t*        out_result,
    sph_error_t*                         out_err);

sph_status_t sph_runtime_eval_embeddings_v15(
    sph_runtime_session_t* session,
    const float*           embeddings,
    uint32_t               num_tokens,
    uint32_t               hidden_size,
    float*                 out_logits,
    uint64_t               logits_cap,
    sph_error_t*           out_err);

sph_status_t sph_runtime_prefix_checkpoint_save_v15(
    sph_runtime_session_t* session,
    uint32_t*              out_checkpoint_pos,
    sph_error_t*           out_err);

sph_status_t sph_runtime_get_prefix_checkpoint_info_v15(
    const sph_runtime_session_t*      session,
    sph_prefix_checkpoint_info_v15_t* out_info);

sph_status_t sph_runtime_session_truncate_kv_v15(
    sph_runtime_session_t* session,
    uint32_t               target_pos,
    sph_error_t*           out_err);

/* ========================================================================== */
/* Phase v2.3 (`v1.6`): In-Process Continuous-Batching Multi-Slot GPU LLM     */
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `uint64_t`, `float`,    */
/* pointers; zero `size_t`, `enum`, `bool`, `long`, or hidden padding under   */
/* `-Wpadded`). Frozen `v1.0.1..v1.5` structs and functions remain untouched. */
/* ========================================================================== */

#define SPH_RUNTIME_V16_ABI_VERSION          1U
#define SPH_LLM_BATCH_V16_MAX_TOPK           64U

#define SPH_V16_LLM_BATCH_OPT_NONE           0U
#define SPH_V16_LLM_BATCH_OPT_TURBO_FP16     (1U << 0)
#define SPH_V16_LLM_BATCH_OPT_ALLOW_SWIZZLE  (1U << 1)
#define SPH_V16_LLM_BATCH_OPT_HOST_EMBED     (1U << 2)
#define SPH_V16_LLM_BATCH_OPT_VALID_MASK     (SPH_V16_LLM_BATCH_OPT_TURBO_FP16 | \
                                              SPH_V16_LLM_BATCH_OPT_ALLOW_SWIZZLE | \
                                              SPH_V16_LLM_BATCH_OPT_HOST_EMBED)

typedef struct sph_llm_batch_pool sph_llm_batch_pool_t;

/* Additive `v16` continuous-batching LLM pool config (`56 B`, 0 padding) */
typedef struct sph_llm_batch_config_v16 {
    uint32_t struct_size;       /* offset  0: == 56U */
    uint32_t version;           /* offset  4: == 1U */
    uint32_t max_seq;           /* offset  8: 0U = model default_max_seq */
    uint32_t max_batch_slots;   /* offset 12: 0U = auto VRAM-aware B_cap */
    uint32_t prefill_chunk;     /* offset 16: 0U = default 512U */
    uint32_t penalty_window;    /* offset 20: 0U = off, UINT32_MAX = unbounded bitset, 1..4096 = sliding */
    uint32_t backend_kind;      /* offset 24: SPH_RUNTIME_BACKEND_AUTO/CUDA/METAL */
    uint32_t device_index;      /* offset 28: GPU device index (0U default) */
    uint32_t flags;             /* offset 32: SPH_V16_LLM_BATCH_OPT_* */
    uint32_t reserved0;         /* offset 36: MUST be 0U */
    uint64_t vram_budget_bytes; /* offset 40: 0ULL = auto (free VRAM - headroom) */
    uint64_t reserved1;         /* offset 48: MUST be 0ULL */
} sph_llm_batch_config_v16_t;

SPH_STATIC_ASSERT(offsetof(sph_llm_batch_config_v16_t, struct_size) == 0U,
                  "sph_llm_batch_config_v16_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_llm_batch_config_v16_t, version) == 4U,
                  "sph_llm_batch_config_v16_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_llm_batch_config_v16_t, vram_budget_bytes) == 40U,
                  "sph_llm_batch_config_v16_t.vram_budget_bytes must be at offset 40");
SPH_STATIC_ASSERT(sizeof(sph_llm_batch_config_v16_t) == 56U,
                  "sph_llm_batch_config_v16_t must be 56 bytes");

/* Additive `v16` continuous-batching LLM pool telemetry (`48 B`, 0 padding) */
typedef struct sph_llm_batch_info_v16 {
    uint32_t struct_size;        /* offset  0: == 48U */
    uint32_t version;            /* offset  4: == 1U */
    uint32_t max_batch_slots;    /* offset  8: effective allocated B_cap */
    uint32_t max_seq;            /* offset 12: effective max_seq per slot */
    uint32_t prefill_chunk;      /* offset 16: effective prefill chunk */
    uint32_t hidden_size;        /* offset 20: model hidden_size (for Loop Guard) */
    uint32_t vocab_size;         /* offset 24: model vocab_size */
    uint32_t swizzle_active;     /* offset 28: 1U if SWZ4 weights active */
    uint64_t weights_vram_bytes; /* offset 32: resident weights VRAM */
    uint64_t pool_vram_bytes;    /* offset 40: total pool VRAM (weights + slots + scratch) */
} sph_llm_batch_info_v16_t;

SPH_STATIC_ASSERT(offsetof(sph_llm_batch_info_v16_t, struct_size) == 0U,
                  "sph_llm_batch_info_v16_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_llm_batch_info_v16_t, weights_vram_bytes) == 32U,
                  "sph_llm_batch_info_v16_t.weights_vram_bytes must be at offset 32");
SPH_STATIC_ASSERT(sizeof(sph_llm_batch_info_v16_t) == 48U,
                  "sph_llm_batch_info_v16_t must be 48 bytes");

/* Additive `v16` per-slot Top-K logits output (`520 B`, 0 padding) */
typedef struct sph_llm_batch_topk_v16 {
    uint32_t count;                              /* offset   0: valid entries in [0..64] */
    uint32_t reserved0;                          /* offset   4: 0U */
    uint32_t ids[SPH_LLM_BATCH_V16_MAX_TOPK];    /* offset   8..263 */
    float    logits[SPH_LLM_BATCH_V16_MAX_TOPK]; /* offset 264..519 */
} sph_llm_batch_topk_v16_t;

SPH_STATIC_ASSERT(offsetof(sph_llm_batch_topk_v16_t, count) == 0U,
                  "sph_llm_batch_topk_v16_t.count must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_llm_batch_topk_v16_t, ids) == 8U,
                  "sph_llm_batch_topk_v16_t.ids must be at offset 8");
SPH_STATIC_ASSERT(offsetof(sph_llm_batch_topk_v16_t, logits) == 264U,
                  "sph_llm_batch_topk_v16_t.logits must be at offset 264");
SPH_STATIC_ASSERT(sizeof(sph_llm_batch_topk_v16_t) == 520U,
                  "sph_llm_batch_topk_v16_t must be 520 bytes");

void sph_llm_batch_config_v16_init(sph_llm_batch_config_v16_t* cfg);
void sph_llm_batch_info_v16_init(sph_llm_batch_info_v16_t* info);

sph_status_t sph_runtime_llm_batch_pool_create_v16(
    const sph_runtime_model_t*        model,
    const sph_llm_batch_config_v16_t* cfg,
    sph_llm_batch_pool_t**            out_pool,
    sph_llm_batch_info_v16_t*         out_info,
    sph_error_t*                      out_err);

void sph_runtime_llm_batch_pool_destroy_v16(sph_llm_batch_pool_t* pool);

sph_status_t sph_runtime_llm_batch_prefill_slot_v16(
    sph_llm_batch_pool_t*     pool,
    uint32_t                  slot_id,
    const uint32_t*           prompt_ids,
    uint32_t                  num_tokens,
    uint32_t                  topk,
    sph_llm_batch_topk_v16_t* out_topk,
    float*                    out_last_hidden,
    uint32_t                  hidden_cap,
    sph_error_t*              out_err);

sph_status_t sph_runtime_llm_batch_decode_step_v16(
    sph_llm_batch_pool_t*     pool,
    uint32_t                  b_act,
    const uint32_t*           slot_ids,
    const uint32_t*           input_tokens,
    const float*              presence_penalties,
    const float*              repeat_penalties,
    const uint32_t*           slot_shadow_lo,
    const uint32_t*           slot_shadow_hi,
    const uint32_t*           slot_reset_pen,
    uint32_t                  topk,
    sph_llm_batch_topk_v16_t* out_topk,
    float*                    out_last_hidden_flat,
    uint64_t                  hidden_flat_cap,
    sph_error_t*              out_err);

/* ========================================================================== */
/* Additive Cohere 10-ms Alignment & Forced Aligner C11 ABI (`v16-align`)     */
/* ========================================================================== */

#define SPH_ASR_ALIGN_V16_ABI_VERSION 1U
#define SPH_V16_ALIGN_OPT_NONE        0U
#define SPH_V16_ALIGN_OPT_VALID_MASK  0U

typedef struct sph_asr_aligned_word_v16 {
    float    start_s;          /* offset  0: 10-ms boundary-head refined start (seconds) */
    float    end_s;            /* offset  4: 10-ms boundary-head refined end (seconds) */
    float    ctc_start_s;      /* offset  8: 80-ms CTC anchor start (seconds) */
    float    ctc_end_s;        /* offset 12: 80-ms CTC anchor end (seconds) */
    float    ctc_mean_logprob; /* offset 16: mean log P(label_t | audio) across aligned CTC frames */
    float    ctc_blank_delta;  /* offset 20: mean [log P(label_t) - log P(blank)] (scale-free) */
    uint32_t matched;          /* offset 24: 1U if aligned to >=1 CTC frame, else 0U */
    uint32_t reserved0;        /* offset 28: 0U */
} sph_asr_aligned_word_v16_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_aligned_word_v16_t, start_s) == 0U,
                  "sph_asr_aligned_word_v16_t.start_s must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_aligned_word_v16_t, ctc_blank_delta) == 20U,
                  "sph_asr_aligned_word_v16_t.ctc_blank_delta must be at offset 20");
SPH_STATIC_ASSERT(sizeof(sph_asr_aligned_word_v16_t) == 32U,
                  "sph_asr_aligned_word_v16_t must be 32 bytes");

typedef struct sph_asr_align_info_v16 {
    uint32_t struct_size;       /* offset  0: == 32U */
    uint32_t version;           /* offset  4: == 1U */
    uint32_t has_align_heads;   /* offset  8: 1U if alignment heads are loaded */
    uint32_t ctc_layer;         /* offset 12: encoder layer index tapped for CTC head */
    uint32_t bnd_layer;         /* offset 16: encoder layer index tapped for 10-ms boundary head */
    uint32_t vocab_size;        /* offset 20: alignment CTC vocab size (incl. blank) */
    uint32_t blank_id;          /* offset 24: alignment CTC blank token ID */
    uint32_t cached_clip_count; /* offset 28: clips currently cached from last transcribe/batch */
} sph_asr_align_info_v16_t;

SPH_STATIC_ASSERT(offsetof(sph_asr_align_info_v16_t, struct_size) == 0U,
                  "sph_asr_align_info_v16_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_asr_align_info_v16_t, cached_clip_count) == 28U,
                  "sph_asr_align_info_v16_t.cached_clip_count must be at offset 28");
SPH_STATIC_ASSERT(sizeof(sph_asr_align_info_v16_t) == 32U,
                  "sph_asr_align_info_v16_t must be 32 bytes");

void sph_asr_align_info_v16_init(sph_asr_align_info_v16_t* info);

sph_status_t sph_runtime_asr_get_align_info_v16(
    const sph_runtime_session_t* session,
    sph_asr_align_info_v16_t*    out_info);

/*
 * Standalone forced alignment over raw 16 kHz mono PCM.
 * Runs the ASR encoder ONLY through `bnd_layer` (skipping upper encoder layers & decoder),
 * executes CTC + 10-ms BoundaryHead on GPU, and runs exact Viterbi + Boundary DP in C++.
 */
sph_status_t sph_runtime_asr_align_words_v16(
    sph_runtime_session_t*      session,
    const float*                pcm_16khz,
    uint64_t                    num_samples,
    const uint32_t*             label_ids_flat,
    uint32_t                    num_labels,
    const uint32_t*             word_label_lens,
    uint32_t                    num_words,
    uint32_t                    flags,
    sph_asr_aligned_word_v16_t* out_words,
    uint32_t                    out_words_cap,
    sph_error_t*                out_err);

/*
 * Zero-reencode alignment on encoder taps cached during the most recent
 * `sph_runtime_asr_transcribe_v14` (`clip_idx == 0`) or `transcribe_batch_v14` call.
 */
sph_status_t sph_runtime_asr_align_cached_v16(
    sph_runtime_session_t*      session,
    uint32_t                    clip_idx,
    const uint32_t*             label_ids_flat,
    uint32_t                    num_labels,
    const uint32_t*             word_label_lens,
    uint32_t                    num_words,
    uint32_t                    flags,
    sph_asr_aligned_word_v16_t* out_words,
    uint32_t                    out_words_cap,
    sph_error_t*                out_err);

/* ========================================================================== */
/* Phase P7 (`v1.7` / `D-28`): Hybrid Observer Loop Guard v2.5 & Batch Damp   */
/*                                                                            */
/* Strictly additive fixed-width C11 ABI (`uint32_t`, `float`, pointers;      */
/* zero `size_t`, `enum`, `bool`, `long`, or hidden padding under `-Wpadded`).*/
/* Frozen `v1.0.1..v1.6` structs and functions above remain untouched.        */
/* ========================================================================== */

#define SPH_LOOP_GUARD_V17_ABI_VERSION    1U
#define SPH_LOOP_GUARD_V17_MAX_CYCLE_TOKS 32U

typedef struct sph_loop_guard_escalation_v17 {
    uint32_t struct_size;         /* offset  0: sizeof(sph_loop_guard_escalation_v17_t) == 184U */
    uint32_t version;             /* offset  4: SPH_LOOP_GUARD_V17_ABI_VERSION (1U) */
    uint32_t escalation_level;    /* offset  8: 0..3 */
    uint32_t consec_triggers;     /* offset 12: sustained trigger streak */
    uint32_t cycle_tok_count;     /* offset 16: unique cycle tokens in [0..32] */
    uint32_t damp_gdn_pulse;      /* offset 20: 1U iff GDN damping pulse fires on this step */
    uint32_t force_think_close;   /* offset 24: 1U iff terminal </think> forced in REASONING */
    uint32_t active_shadow_valid; /* offset 28: 1U iff sticky shadow band active */
    uint32_t sticky_shadow_lo;    /* offset 32: sacred_floor <= sticky_shadow_lo */
    uint32_t sticky_shadow_hi;    /* offset 36: sticky_shadow_lo <= sticky_shadow_hi <= pos */
    float    cycle_logit_penalty; /* offset 40: >= 0.0f subtracted from cycle_tok_ids */
    float    think_close_boost;   /* offset 44: >= 0.0f added to think_close_token_id */
    float    gdn_damp_factor;     /* offset 48: 1.0f normally, 0.5f iff damp_gdn_pulse == 1U */
    uint32_t reserved0;           /* offset 52: 0U */
    uint32_t cycle_tok_ids[SPH_LOOP_GUARD_V17_MAX_CYCLE_TOKS]; /* offset 56..183 */
} sph_loop_guard_escalation_v17_t;

SPH_STATIC_ASSERT(offsetof(sph_loop_guard_escalation_v17_t, struct_size) == 0U,
                  "sph_loop_guard_escalation_v17_t.struct_size must be at offset 0");
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_escalation_v17_t, version) == 4U,
                  "sph_loop_guard_escalation_v17_t.version must be at offset 4");
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_escalation_v17_t, cycle_logit_penalty) == 40U,
                  "sph_loop_guard_escalation_v17_t.cycle_logit_penalty must be at offset 40");
SPH_STATIC_ASSERT(offsetof(sph_loop_guard_escalation_v17_t, cycle_tok_ids) == 56U,
                  "sph_loop_guard_escalation_v17_t.cycle_tok_ids must be at offset 56");
SPH_STATIC_ASSERT(sizeof(sph_loop_guard_escalation_v17_t) == 184U,
                  "sph_loop_guard_escalation_v17_t must be 184 bytes");

void sph_loop_guard_escalation_v17_init(sph_loop_guard_escalation_v17_t* out);

sph_status_t sph_loop_guard_get_escalation_v17(
    const sph_loop_guard_t*          guard,
    sph_loop_guard_escalation_v17_t* out_esc,
    sph_error_t*                     out_err);

sph_status_t sph_runtime_llm_batch_damp_gdn_v17(
    sph_llm_batch_pool_t* pool,
    uint32_t              slot_id,
    float                 damp_factor,
    sph_error_t*          out_err);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SPH_RUNTIME_H */
