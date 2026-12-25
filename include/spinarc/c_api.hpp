// Definitions of the C interface. Include in exactly one C++ file.
#pragma once
#include <new>
#include "spinarc.h"
#include "spinarc.hpp"

struct spn_base { std::shared_ptr<const spinarc::Blob> blob; };
struct spn_router { spinarc::Router router; };

static_assert(sizeof(spn_decision) == sizeof(spinarc::Decision) && offsetof(spn_decision, epoch) == offsetof(spinarc::Decision, epoch) &&
                  offsetof(spn_decision, probs) == offsetof(spinarc::Decision, probs) && offsetof(spn_decision, tools) == offsetof(spinarc::Decision, tools),
              "spn_decision and spinarc::Decision must match");

#define SPN_SAME(c_name, cpp_name) static_assert(uint32_t(c_name) == uint32_t(spinarc::cpp_name), #c_name " and " #cpp_name " must match")
SPN_SAME(SPN_OK, Status::kOk);
SPN_SAME(SPN_STATUS_BAD_MAGIC, Status::kBadMagic);
SPN_SAME(SPN_STATUS_BAD_VERSION, Status::kBadVersion);
SPN_SAME(SPN_STATUS_TRUNCATED, Status::kTruncated);
SPN_SAME(SPN_STATUS_MISALIGNED, Status::kMisaligned);
SPN_SAME(SPN_STATUS_CORRUPT, Status::kCorrupt);
SPN_SAME(SPN_STATUS_DIGEST_MISMATCH, Status::kDigestMismatch);
SPN_SAME(SPN_STATUS_UNSUPPORTED, Status::kUnsupported);
SPN_SAME(SPN_STATUS_INDEX_FULL, Status::kIndexFull);
SPN_SAME(SPN_STATUS_TAG_ALIAS, Status::kTagAlias);
SPN_SAME(SPN_STATUS_CAPACITY, Status::kCapacity);
SPN_SAME(SPN_STATUS_NOT_FOUND, Status::kNotFound);
SPN_SAME(SPN_STATUS_DUPLICATE, Status::kDuplicate);
SPN_SAME(SPN_STATUS_INVALID_ARGUMENT, Status::kInvalidArgument);
SPN_SAME(SPN_ABSTAIN, Action::kAbstain);
SPN_SAME(SPN_SHORTLIST, Action::kShortlist);
SPN_SAME(SPN_DIRECT, Action::kDirect);
SPN_SAME(SPN_FLAG_NO_EVIDENCE, kFlagNoEvidence);
SPN_SAME(SPN_FLAG_NO_TOOLS, kFlagNoTools);
SPN_SAME(SPN_FLAG_OUT_OF_SCOPE, kFlagOutOfScope);
SPN_SAME(SPN_FLAG_LOW_CONFIDENCE, kFlagLowConfidence);
SPN_SAME(SPN_FLAG_WARMUP, kFlagWarmup);
SPN_SAME(SPN_FLAG_AUDITED, kFlagAudited);
SPN_SAME(SPN_FLAG_NEGATION, kFlagNegation);
SPN_SAME(SPN_FLAG_ARGS_UNRESOLVED, kFlagArgsUnresolved);
SPN_SAME(SPN_FLAG_YOUNG_TOOL, kFlagYoungTool);
SPN_SAME(SPN_FLAG_UNCALIBRATED, kFlagUncalibrated);
SPN_SAME(SPN_FLAG_LIST_CUT, kFlagListCut);
SPN_SAME(SPN_FLAG_TEXT_CUT, kFlagTextCut);
SPN_SAME(SPN_FLAG_WEAK_SCOPE, kFlagWeakScope);
SPN_SAME(SPN_SAME_TYPE_ARGS, kSameTypeArgs);
SPN_SAME(SPN_REQUIRES_ARGS, kRequiresArgs);
SPN_SAME(SPN_GATE_ENERGY, ScopeGate::kEnergy);
SPN_SAME(SPN_GATE_PROTOTYPE, ScopeGate::kPrototype);
SPN_SAME(SPN_GATE_BONFERRONI_DUAL, ScopeGate::kBonferroniDual);
#undef SPN_SAME

namespace spinarc {
namespace detail {
/// Runs fn if the caller's pointers are usable. No C++ exception may cross the C boundary; the only one the library can
/// raise is running out of memory.
template <class Fn>
int guarded(bool usable, Fn&& fn) noexcept {
  if (!usable) return int(Status::kInvalidArgument);
  try { return int(fn()); } catch (...) { return int(Status::kCapacity); }
}
inline RouteScratch& thread_scratch() {
  thread_local std::unique_ptr<RouteScratch> s;
  if (!s) {
    std::random_device rd;
    s.reset(new RouteScratch(uint64_t(rd()) << 32 | rd()));
  }
  return *s;
}
}  // namespace detail
}  // namespace spinarc

extern "C" {
const char* spn_status_name(int status) { return spinarc::status_name(spinarc::Status(status)); }

int spn_base_open(const char* path, spn_base** out) {
  return spinarc::detail::guarded(path && out, [&] {
    auto blob = std::make_shared<spinarc::Blob>(spinarc::Blob::open(path));
    if (!*blob) return spinarc::Status::kNotFound;
    spinarc::BaseTable t;
    const spinarc::Status st = spinarc::parse_base(blob->data(), blob->size(), &t);
    if (st == spinarc::Status::kOk) *out = new spn_base{std::move(blob)};
    return st;
  });
}
void spn_base_close(spn_base* base) { delete base; }

int spn_router_open(const spn_base* base, const char* delta_path, double alpha, float audit_rate, spn_router** out) {
  return spinarc::detail::guarded(base && out, [&] {
    if (!(alpha > 0 && alpha < 1) || !(audit_rate >= 0.f && audit_rate <= 1.f)) return spinarc::Status::kInvalidArgument;
    spinarc::Blob delta;
    if (delta_path && !(delta = spinarc::Blob::open(delta_path))) return spinarc::Status::kNotFound;
    spinarc::Status st;
    auto table = spinarc::Table::make(base->blob, std::move(delta), &st);
    if (!table) return st;
    spinarc::Router::Options opt;
    opt.alpha = alpha;
    opt.audit_rate = audit_rate;
    *out = new spn_router{spinarc::Router(std::move(table), opt)};
    return st;
  });
}
void spn_router_close(spn_router* r) { delete r; }

int spn_router_save(const spn_router* r, const char* path) {
  return spinarc::detail::guarded(r && path, [&] {
    const std::vector<uint8_t> image = r->router.save();
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return spinarc::Status::kNotFound;
    const bool ok = std::fwrite(image.data(), 1, image.size(), f) == image.size();
    return std::fclose(f) == 0 && ok ? spinarc::Status::kOk : spinarc::Status::kTruncated;
  });
}
int spn_router_load(spn_router* r, const char* path) {
  return spinarc::detail::guarded(r && path, [&] {
    const spinarc::Blob file = spinarc::Blob::open(path);
    return file ? r->router.load(file) : spinarc::Status::kNotFound;
  });
}

int spn_register_route(spn_router* r, const char* description, size_t len, uint32_t flags, int32_t converse_of, uint32_t* tool, uint64_t* example_id) {
  return spinarc::detail::guarded(r && (description || !len), [&] { return r->router.register_route(description, len, {flags, converse_of}, tool, example_id); });
}
int spn_register_route_json(spn_router* r, const char* schema_json, size_t len, uint32_t flags, int32_t converse_of, uint32_t* tool, uint64_t* example_id) {
  return spinarc::detail::guarded(r && schema_json && len > 0, [&] { return r->router.register_route_json(schema_json, len, {flags, converse_of}, tool, example_id); });
}
int spn_remove_route(spn_router* r, uint32_t tool) {
  return spinarc::detail::guarded(r != nullptr, [&] { return r->router.remove_route(tool); });
}
int spn_learn(spn_router* r, const char* text, size_t len, uint32_t tool, uint64_t* id) {
  return spinarc::detail::guarded(r && text, [&] { return r->router.learn(text, len, tool, id); });
}
int spn_append(spn_router* r, const char* text, size_t len, uint32_t tool, uint64_t* id) {
  return spinarc::detail::guarded(r && text, [&] { return r->router.append(text, len, tool, id); });
}
int spn_register_routes_batch(spn_router* r, const char* utf8, const uint32_t* offsets,
                              const uint32_t* flags, const int32_t* converse_of, const uint8_t* is_json,
                              size_t n, uint32_t* out_tools, uint64_t* out_example_ids) {
  return spinarc::detail::guarded(r && (!n || (utf8 && offsets)), [&] {
    for (size_t i = 0; i < n; ++i)
      if (offsets[i + 1] < offsets[i]) return spinarc::Status::kInvalidArgument;
    std::vector<spinarc::Router::BatchRouteSpec> specs(n);
    for (size_t i = 0; i < n; ++i) {
      specs[i].text = utf8 + offsets[i];
      specs[i].len = offsets[i + 1] - offsets[i];
      specs[i].info.flags = flags ? flags[i] : 0u;
      specs[i].info.converse_of = converse_of ? converse_of[i] : -1;
      specs[i].is_json = (is_json && is_json[i]) ? 1u : 0u;
    }
    return r->router.register_routes_batch(specs.data(), n, out_tools, out_example_ids);
  });
}
int spn_unlearn(spn_router* r, uint64_t id) {
  return spinarc::detail::guarded(r != nullptr, [&] { return r->router.unlearn(id); });
}
int spn_compact(spn_router* r, float rel_tol, double* certificate) {
  return spinarc::detail::guarded(r && rel_tol > 0.f && rel_tol < 1.f, [&] {
    const auto report = r->router.compact(rel_tol);
    if (certificate) *certificate = report.certificate;
    return spinarc::Status::kOk;
  });
}
int spn_enable_lexical_shadow(spn_router* r, const char* anchor_utf8, const uint32_t* anchor_offsets,
                              size_t n_anchors, float lambda_weight, float beta, uint32_t top_k, float kappa) {
  return spinarc::detail::guarded(r && (!n_anchors || (anchor_utf8 && anchor_offsets)), [&] {
    if (!(lambda_weight >= 0.f) || !(beta > 0.f) || top_k == 0 || !(kappa >= 0.f))
      return spinarc::Status::kInvalidArgument;
    std::vector<std::string> anchors;
    anchors.reserve(n_anchors);
    for (size_t i = 0; i < n_anchors; ++i) {
      if (anchor_offsets[i + 1] < anchor_offsets[i]) return spinarc::Status::kInvalidArgument;
      anchors.emplace_back(anchor_utf8 + anchor_offsets[i], anchor_offsets[i + 1] - anchor_offsets[i]);
    }
    spinarc::LexicalShadowOptions opt;
    opt.lambda = lambda_weight;
    opt.beta = beta;
    opt.top_k = top_k;
    opt.kappa = kappa;
    r->router.enable_lexical_shadow(anchors, opt);
    return spinarc::Status::kOk;
  });
}
int spn_disable_lexical_shadow(spn_router* r) {
  return spinarc::detail::guarded(r != nullptr, [&] { r->router.disable_lexical_shadow(); return spinarc::Status::kOk; });
}
int spn_enable_table_shadow(spn_router* r, const spn_base* sec_base, const char* sec_delta_path,
                            const char* anchor_utf8, const uint32_t* anchor_offsets, size_t n_anchors,
                            float lambda_weight, float beta, uint32_t top_k) {
  return spinarc::detail::guarded(r && sec_base && (!n_anchors || (anchor_utf8 && anchor_offsets)), [&] {
    if (!(lambda_weight >= 0.f) || !(beta > 0.f) || top_k == 0)
      return spinarc::Status::kInvalidArgument;
    spinarc::Blob delta;
    if (sec_delta_path && !(delta = spinarc::Blob::open(sec_delta_path))) return spinarc::Status::kNotFound;
    spinarc::Status st;
    auto sec_table = spinarc::Table::make(sec_base->blob, std::move(delta), &st);
    if (!sec_table) return st;
    std::vector<std::string> anchors;
    anchors.reserve(n_anchors);
    for (size_t i = 0; i < n_anchors; ++i) {
      if (anchor_offsets[i + 1] < anchor_offsets[i]) return spinarc::Status::kInvalidArgument;
      anchors.emplace_back(anchor_utf8 + anchor_offsets[i], anchor_offsets[i + 1] - anchor_offsets[i]);
    }
    spinarc::TableShadowOptions opt;
    opt.lambda = lambda_weight;
    opt.beta = beta;
    opt.top_k = top_k;
    return r->router.enable_table_shadow(std::move(sec_table), anchors, opt);
  });
}
int spn_disable_table_shadow(spn_router* r) {
  return spinarc::detail::guarded(r != nullptr, [&] { r->router.disable_table_shadow(); return spinarc::Status::kOk; });
}
int spn_set_scope_gate(spn_router* r, uint32_t gate_mode) {
  return spinarc::detail::guarded(r != nullptr, [&] { return r->router.set_scope_gate(spinarc::ScopeGate(gate_mode)); });
}
int spn_calibrate(spn_router* r) {
  return spinarc::detail::guarded(r != nullptr, [&] { r->router.calibrate(); return spinarc::Status::kOk; });
}
int spn_calibrate_heldout(spn_router* r, const char* utf8, const uint32_t* text_offsets,
                          const uint32_t* gold_ids, const uint32_t* gold_offsets, size_t n_queries,
                          double eps_set, double eps_scope, int clauses_mode) {
  return spinarc::detail::guarded(r && utf8 && text_offsets && gold_ids && gold_offsets && n_queries > 0, [&] {
    std::vector<spinarc::Router::HeldoutTextQuery> qs(n_queries);
    for (size_t i = 0; i < n_queries; ++i) {
      if (text_offsets[i + 1] < text_offsets[i] || gold_offsets[i + 1] <= gold_offsets[i])
        return spinarc::Status::kInvalidArgument;
      qs[i].text = utf8 + text_offsets[i];
      qs[i].len = text_offsets[i + 1] - text_offsets[i];
      qs[i].gold = gold_ids + gold_offsets[i];
      qs[i].n_gold = gold_offsets[i + 1] - gold_offsets[i];
    }
    return clauses_mode ? r->router.calibrate_clauses_heldout(qs.data(), n_queries, eps_set, eps_scope)
                        : r->router.calibrate_heldout(qs.data(), n_queries, eps_set, eps_scope);
  });
}
int spn_get_policy(const spn_router* r, spn_policy_info* out) {
  return spinarc::detail::guarded(r && out, [&] {
    const spinarc::Policy& p = r->router.policy();
    out->direct_above = p.direct_above;
    out->energy_min = p.energy_min;
    out->proto_min = p.proto_min;
    for (int i = 0; i < 6; ++i) out->set_quantile[i] = p.set_quantile[i];
    out->audit_rate = p.audit_rate;
    out->min_direct_shots = p.min_direct_shots;
    out->calibrated = p.calibrated;
    out->weak_energy = p.weak_energy;
    out->gate_mode = p.gate_mode;
    return spinarc::Status::kOk;
  });
}
int spn_record_outcome(spn_router* r, const spn_decision* d, int correct) {
  return spinarc::detail::guarded(r && d, [&] {
    spinarc::Decision x;
    std::memcpy(&x, d, sizeof x);
    return r->router.record_outcome(x, correct != 0) ? spinarc::Status::kOk : spinarc::Status::kInvalidArgument;
  });
}

int spn_route(const spn_router* r, const char* text, size_t len, spn_decision* out) {
  return spinarc::detail::guarded(r && (text || !len) && out, [&] {
    spinarc::Decision d;
    r->router.route(text, len, spinarc::detail::thread_scratch(), &d);
    std::memcpy(out, &d, sizeof d);
    return spinarc::Status::kOk;
  });
}
int spn_route_batch(const spn_router* r, const char* utf8, const uint32_t* offsets, size_t n, spn_decision* out) {
  return spinarc::detail::guarded(r && spinarc::Router::batch_ok(utf8, offsets, n, out), [&] {
    return r->router.route_batch(utf8, offsets, n, spinarc::detail::thread_scratch(), reinterpret_cast<spinarc::Decision*>(out));
  });
}
int spn_rank(const spn_router* r, const char* text, size_t len, uint32_t* out_tools, float* out_logits, size_t max_out, size_t* out_n) {
  return spinarc::detail::guarded(r && (text || !len) && out_tools && out_n, [&] {
    *out_n = r->router.rank(text, len, spinarc::detail::thread_scratch(), out_tools, out_logits, max_out);
    return spinarc::Status::kOk;
  });
}
int spn_route_clauses(const spn_router* r, const char* text, size_t len, uint32_t* out_tools, float* out_probs, size_t max_out, int* out_abstained, size_t* out_n) {
  return spinarc::detail::guarded(r && (text || !len) && out_tools && out_n, [&] {
    bool abst = false;
    *out_n = r->router.route_clauses(text, len, spinarc::detail::thread_scratch(), out_tools, out_probs, max_out, &abst);
    if (out_abstained) *out_abstained = abst ? 1 : 0;
    return spinarc::Status::kOk;
  });
}
uint32_t spn_router_dim(const spn_router* r) { return r ? r->router.head().dim() : 0u; }
int spn_encode(const spn_router* r, const char* text, size_t len, float* out_z, float* out_radius, uint32_t* out_hits) {
  return spinarc::detail::guarded(r && (text || !len) && out_z, [&] {
    spinarc::RouteScratch& s = spinarc::detail::thread_scratch();
    r->router.encode_text(text ? text : "", len, s.encoder, &s.z);
    std::memcpy(out_z, s.z.z, r->router.head().dim() * sizeof(float));
    if (out_radius) *out_radius = s.z.radius;
    if (out_hits) *out_hits = s.z.hits;
    return spinarc::Status::kOk;
  });
}
int spn_encode_batch(const spn_router* r, const char* utf8, const uint32_t* offsets, size_t n, float* out_z, float* out_radii, uint32_t* out_hits) {
  return spinarc::detail::guarded(r && spinarc::Router::batch_ok(utf8, offsets, n, out_z), [&] {
    spinarc::RouteScratch& s = spinarc::detail::thread_scratch();
    const uint32_t dim = r->router.head().dim();
    for (size_t i = 0; i < n; ++i) {
      r->router.encode_text(utf8 + offsets[i], offsets[i + 1] - offsets[i], s.encoder, &s.z);
      std::memcpy(out_z + i * dim, s.z.z, dim * sizeof(float));
      if (out_radii) out_radii[i] = s.z.radius;
      if (out_hits) out_hits[i] = s.z.hits;
    }
    return spinarc::Status::kOk;
  });
}
size_t spn_extract_schema_text(const char* schema_json, size_t len, char* out, size_t cap) {
  return spinarc::extract_schema_text(schema_json, len, out, cap);
}
size_t spn_write_tools_json(const spn_decision* d, const char* const* tool_json, size_t n_tools, char* out, size_t cap) {
  if (!d || (!tool_json && n_tools) || (!out && cap)) return 0;
  spinarc::Decision x;
  std::memcpy(&x, d, sizeof x);
  return spinarc::write_tools_json(x, tool_json, n_tools, out, cap);
}
}  // extern "C"
