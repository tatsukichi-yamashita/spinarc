/* Spinarc v1.0 C interface (C11 / C++17). Define it in exactly one C++ file by including spinarc/c_api.hpp.
 *
 * Threads: spn_route and spn_route_batch may run in any number of threads on one router. All other functions that take
 * a router belong to one writer thread. Memory: the first route call of a thread allocates its scratch (about 75 KB);
 * later calls allocate nothing. Text is UTF-8 and need not be null-terminated.
 *
 * Functions of type int return SPN_OK or another SPN_STATUS_* value and check their arguments: a null pointer where this
 * header does not allow one gives SPN_STATUS_INVALID_ARGUMENT, and outputs are written only on success. After
 * SPN_STATUS_CAPACITY from a writer function because memory ran out, close the router and load its last saved state. */
#ifndef SPINARC_H
#define SPINARC_H
#include <stddef.h>
#include <stdint.h>
#if defined(_WIN32) && defined(SPN_BUILDING_DLL)
#define SPN_API __declspec(dllexport)
#elif defined(SPN_BUILDING_DLL) && (defined(__GNUC__) || defined(__clang__))
#define SPN_API __attribute__((visibility("default")))
#else
#define SPN_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct spn_base spn_base;
typedef struct spn_router spn_router;

enum {
  SPN_OK = 0,
  SPN_STATUS_BAD_MAGIC = 1,
  SPN_STATUS_BAD_VERSION = 2,
  SPN_STATUS_TRUNCATED = 3,
  SPN_STATUS_MISALIGNED = 4,
  SPN_STATUS_CORRUPT = 5,
  SPN_STATUS_DIGEST_MISMATCH = 6, /* the file belongs to another base or delta */
  SPN_STATUS_UNSUPPORTED = 7,
  SPN_STATUS_INDEX_FULL = 8,
  SPN_STATUS_TAG_ALIAS = 9,
  SPN_STATUS_CAPACITY = 10, /* too many tools or examples, or out of memory */
  SPN_STATUS_NOT_FOUND = 11, /* no such file (or an empty one), tool or example */
  SPN_STATUS_DUPLICATE = 12,
  SPN_STATUS_INVALID_ARGUMENT = 13
};

enum { SPN_ABSTAIN = 0, SPN_SHORTLIST = 1, SPN_DIRECT = 2 }; /* spn_decision.action */

/* spn_decision.flags: why the action is not DIRECT, or what the caller should know. */
enum {
  SPN_FLAG_NO_EVIDENCE = 1 << 0,     /* no feature of the text is in the table */
  SPN_FLAG_NO_TOOLS = 1 << 1,
  SPN_FLAG_OUT_OF_SCOPE = 1 << 2,
  SPN_FLAG_LOW_CONFIDENCE = 1 << 3,  /* confidence not above the risk-controlled threshold */
  SPN_FLAG_WARMUP = 1 << 4,          /* too few labelled outcomes: nothing runs directly yet */
  SPN_FLAG_AUDITED = 1 << 5,         /* escalated at random so that the thresholds stay honest */
  SPN_FLAG_NEGATION = 1 << 6,        /* the text says not to do something */
  SPN_FLAG_ARGS_UNRESOLVED = 1 << 7, /* two arguments could be swapped, or the converse tool fits as well */
  SPN_FLAG_YOUNG_TOOL = 1 << 8,
  SPN_FLAG_UNCALIBRATED = 1 << 9,
  SPN_FLAG_LIST_CUT = 1 << 10,       /* more tools qualified than fit: offer all tools instead */
  SPN_FLAG_TEXT_CUT = 1 << 11,
  SPN_FLAG_WEAK_SCOPE = 1 << 12      /* the scope gate could not judge this text well */
};

enum {
  SPN_SAME_TYPE_ARGS = 1, /* two arguments of the tool could be swapped */
  SPN_REQUIRES_ARGS = 2   /* parameterized / state-mutating tool: never bypass LLM via DIRECT */
};

enum {
  SPN_GATE_ENERGY = 0,          /* radius-modulated energy E(x) >= energy_min */
  SPN_GATE_PROTOTYPE = 1,       /* max unit-prototype cosine S_proto(z) >= proto_min */
  SPN_GATE_BONFERRONI_DUAL = 2  /* split-budget Bonferroni intersection E_min(eps/2) ^ S_proto(eps/2) */
};

typedef struct spn_decision {
  uint32_t action, flags, n_tools;
  uint32_t calibration; /* 1: report a label for this query through spn_record_outcome */
  uint64_t epoch;
  float confidence, p1, energy, radius;
  float probs[16];
  uint16_t tools[16]; /* indices in registration order */
} spn_decision;

SPN_API const char* spn_status_name(int status);

SPN_API int spn_base_open(const char* base_path, spn_base** out);
SPN_API void spn_base_close(spn_base* base); /* may be NULL; routers opened from it stay valid */

/* delta_path may be NULL. alpha: accepted share of wrong direct runs; audit_rate: share of traffic always escalated. */
SPN_API int spn_router_open(const spn_base* base, const char* delta_path, double alpha, float audit_rate, spn_router** out);
SPN_API void spn_router_close(spn_router* router); /* may be NULL; no route call may be running */
SPN_API int spn_router_save(const spn_router* router, const char* path);
SPN_API int spn_router_load(spn_router* router, const char* path); /* only into a router without tools */

/* The description becomes an ordinary example; *example_id is what spn_unlearn needs to replace it later. len = 0: no
 * description, *example_id = 0. converse_of: the tool with the opposite direction, or -1. tool and example_id may be NULL. */
SPN_API int spn_register_route(spn_router* router, const char* description, size_t len, uint32_t flags, int32_t converse_of, uint32_t* tool, uint64_t* example_id);
/* Registers a tool from an OpenAI / MCP function-calling JSON schema. Its description is what spn_extract_schema_text() returns. */
SPN_API int spn_register_route_json(spn_router* router, const char* schema_json, size_t len, uint32_t flags, int32_t converse_of, uint32_t* tool, uint64_t* example_id);
SPN_API int spn_remove_route(spn_router* router, uint32_t tool); /* the numbers of the other tools do not change */
SPN_API int spn_learn(spn_router* router, const char* text, size_t len, uint32_t tool, uint64_t* example_id); /* example_id may be NULL */
/* Appends a labelled example without solving online; call spn_compact() once after a bulk batch. */
SPN_API int spn_append(spn_router* router, const char* text, size_t len, uint32_t tool, uint64_t* example_id);
/* Bulk-registers n tools (descriptions or JSON schemas when is_json[i] != 0) with a single compaction + publish. */
SPN_API int spn_register_routes_batch(spn_router* router, const char* utf8, const uint32_t* offsets,
                              const uint32_t* flags, const int32_t* converse_of, const uint8_t* is_json,
                              size_t n, uint32_t* out_tools, uint64_t* out_example_ids);
SPN_API int spn_unlearn(spn_router* router, uint64_t example_id);
SPN_API int spn_compact(spn_router* router, float rel_tol, double* certificate); /* rel_tol: 0.001; certificate may be NULL */
typedef struct spn_policy_info {
  float direct_above, energy_min, proto_min;
  float set_quantile[6];
  float audit_rate;
  uint32_t min_direct_shots, calibrated, weak_energy, gate_mode;
} spn_policy_info;

/* Zero-label Cross-Space Shadow Residualization (disabled by default; 0 overhead while disabled).
 * Pass anchor_utf8 = NULL / n_anchors = 0 to auto-seed the anchor bank from registered tool & support texts. */
SPN_API int spn_enable_lexical_shadow(spn_router* router, const char* anchor_utf8, const uint32_t* anchor_offsets,
                              size_t n_anchors, float lambda_weight, float beta, uint32_t top_k, float kappa);
SPN_API int spn_disable_lexical_shadow(spn_router* router);
SPN_API int spn_enable_table_shadow(spn_router* router, const spn_base* sec_base, const char* sec_delta_path,
                            const char* anchor_utf8, const uint32_t* anchor_offsets, size_t n_anchors,
                            float lambda_weight, float beta, uint32_t top_k);
SPN_API int spn_disable_table_shadow(spn_router* router);

SPN_API int spn_set_scope_gate(spn_router* router, uint32_t gate_mode);
SPN_API int spn_calibrate(spn_router* router);
SPN_API int spn_calibrate_heldout(spn_router* router, const char* utf8, const uint32_t* text_offsets,
                          const uint32_t* gold_ids, const uint32_t* gold_offsets, size_t n_queries,
                          double eps_set, double eps_scope, int clauses_mode);
SPN_API int spn_get_policy(const spn_router* router, spn_policy_info* out);
SPN_API int spn_record_outcome(spn_router* router, const spn_decision* decision, int first_tool_was_correct);

SPN_API int spn_route(const spn_router* router, const char* text, size_t len, spn_decision* out);
/* Text i is utf8[offsets[i] .. offsets[i + 1]): n + 1 offsets that never decrease. */
SPN_API int spn_route_batch(const spn_router* router, const char* utf8, const uint32_t* offsets, size_t n, spn_decision* out);
/* Top-K zero-heap logit ranking across all routable tools. Writes up to max_out items and stores count in *out_n. */
SPN_API int spn_rank(const spn_router* router, const char* text, size_t len, uint32_t* out_tools, float* out_logits, size_t max_out, size_t* out_n);
/* Multi-clause split-conformal routing for compound requests. */
SPN_API int spn_route_clauses(const spn_router* router, const char* text, size_t len, uint32_t* out_tools, float* out_probs, size_t max_out, int* out_abstained, size_t* out_n);
/* Encodes UTF-8 text into a D-dimensional unit vector (out_z must hold at least spn_router_dim(router) floats). */
SPN_API uint32_t spn_router_dim(const spn_router* router);
SPN_API int spn_encode(const spn_router* router, const char* text, size_t len, float* out_z, float* out_radius, uint32_t* out_hits);
SPN_API int spn_encode_batch(const spn_router* router, const char* utf8, const uint32_t* offsets, size_t n, float* out_z, float* out_radii, uint32_t* out_hits);

/* Writes the tool's name, its description and the values its parameters can take, in document order and without JSON syntax.
   Works like snprintf: returns the full length without the final 0; the text was cut if that is >= cap. Never allocates. */
SPN_API size_t spn_extract_schema_text(const char* schema_json, size_t len, char* out, size_t cap);

/* Writes the JSON array of the tools of a decision. tool_json[i], i < n_tools, is the serialised definition of tool i and is
 * copied verbatim. Returns the length without the terminating null; the output is complete if that is < cap. Returns 0 if
 * the decision names a tool without a definition or a pointer is NULL. */
SPN_API size_t spn_write_tools_json(const spn_decision* decision, const char* const* tool_json, size_t n_tools, char* out, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
