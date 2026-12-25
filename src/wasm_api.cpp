// Spinarc v1.0 — Native WebAssembly (WASM SIMD128) C++17 Bridge
// Compiles the zero-dependency C++17 Spinarc engine (256-D .spnx Cuckoo table, causal discourse pooling,
// zero-label LexicalShadow, online LiveHead learn/unlearn/compact, RiskController, and Energy/Prototype/Bonferroni
// ScopeGates) directly to WebAssembly SIMD128 for zero-server browser & Node.js execution.
#include "spinarc/spinarc.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#define SPN_WASM_API EMSCRIPTEN_KEEPALIVE
#else
#define SPN_WASM_API
#endif

namespace {

using namespace spinarc;

struct WasmTableHandle {
  std::shared_ptr<const Table> table;
  size_t base_bytes = 0;
  size_t delta_bytes = 0;
};

struct WasmRouterHandle {
  std::shared_ptr<const Table> table;
  std::unique_ptr<Router> router;
  RouteScratch scratch{0x53504E5741534D31ull};
  std::vector<std::string> tool_keys;
  bool shadow_on = false;
  WasmRouterHandle(std::shared_ptr<const Table> t, const Router::Options& opt)
      : table(std::move(t)), router(std::make_unique<Router>(table, opt)) {}
};

static std::string g_json_buf;
static std::string g_err_buf;

static void set_status_err(const char* where, Status st) {
  g_err_buf.clear();
  g_err_buf.append(where);
  g_err_buf.append(": status=");
  g_err_buf.append(std::to_string(uint32_t(st)));
}

static void json_escape_append(std::string& dst, const char* s, size_t len) {
  dst.push_back('"');
  for (size_t i = 0; i < len; ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    switch (c) {
      case '"':  dst.append("\\\""); break;
      case '\\': dst.append("\\\\"); break;
      case '\b': dst.append("\\b"); break;
      case '\f': dst.append("\\f"); break;
      case '\n': dst.append("\\n"); break;
      case '\r': dst.append("\\r"); break;
      case '\t': dst.append("\\t"); break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
          dst.append(buf);
        } else {
          dst.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  dst.push_back('"');
}

static void json_f64_append(std::string& dst, double v, int prec = 5) {
  if (!std::isfinite(v)) {
    dst.append("null");
    return;
  }
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.*f", prec, v);
  dst.append(buf);
}

static void json_sci_append(std::string& dst, double v) {
  if (!std::isfinite(v)) {
    dst.append("null");
    return;
  }
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.3e", v);
  dst.append(buf);
}

static const char* action_name(uint32_t a) noexcept {
  switch (Action(a)) {
    case Action::kDirect:    return "DIRECT";
    case Action::kShortlist: return "SHORTLIST";
    case Action::kAbstain:   return "ABSTAIN";
  }
  return "ABSTAIN";
}

static const char* gate_name(uint32_t g) noexcept {
  switch (ScopeGate(g)) {
    case ScopeGate::kEnergy:         return "energy";
    case ScopeGate::kPrototype:      return "prototype";
    case ScopeGate::kBonferroniDual: return "bonferroni";
  }
  return "energy";
}

}  // namespace

extern "C" {

SPN_WASM_API const char* spn_wasm_version() {
#if defined(__wasm_simd128__)
  return "1.0.0-wasm-simd128";
#else
  return "1.0.0-wasm";
#endif
}

SPN_WASM_API const char* spn_wasm_last_error() {
  return g_err_buf.c_str();
}

SPN_WASM_API void* spn_wasm_table_from_bytes(
    const uint8_t* base_ptr, uint32_t base_len,
    const uint8_t* delta_ptr, uint32_t delta_len) {
  g_err_buf.clear();
  if (!base_ptr || base_len == 0) {
    g_err_buf = "spn_wasm_table_from_bytes: empty base buffer";
    return nullptr;
  }
  auto base_blob = std::make_shared<Blob>(Blob::copy_of(base_ptr, size_t(base_len)));
  if (!*base_blob) {
    g_err_buf = "spn_wasm_table_from_bytes: out of memory copying base";
    return nullptr;
  }
  Blob delta_blob;
  if (delta_ptr && delta_len > 0) {
    delta_blob = Blob::copy_of(delta_ptr, size_t(delta_len));
    if (!delta_blob) {
      g_err_buf = "spn_wasm_table_from_bytes: out of memory copying delta";
      return nullptr;
    }
  }
  Status st = Status::kOk;
  auto tbl = Table::make(std::move(base_blob), std::move(delta_blob), &st);
  if (!tbl || st != Status::kOk) {
    set_status_err("Table::make", st);
    return nullptr;
  }
  return new WasmTableHandle{std::move(tbl), size_t(base_len), size_t(delta_len)};
}

SPN_WASM_API void spn_wasm_table_destroy(void* handle) {
  delete static_cast<WasmTableHandle*>(handle);
}

SPN_WASM_API const char* spn_wasm_table_info_json(const void* handle) {
  const auto* h = static_cast<const WasmTableHandle*>(handle);
  g_json_buf.clear();
  if (!h || !h->table) {
    g_json_buf = "{\"ok\":false}";
    return g_json_buf.c_str();
  }
  const FileHeader* hdr = h->table->base().header;
  char hex[24];
  std::snprintf(hex, sizeof(hex), "0x%016llx", static_cast<unsigned long long>(h->table->digest()));
  g_json_buf.append("{\"ok\":true,\"dim\":");
  g_json_buf.append(std::to_string(h->table->view().dim));
  g_json_buf.append(",\"rows\":");
  g_json_buf.append(std::to_string(hdr ? hdr->n_rows : 0u));
  g_json_buf.append(",\"buckets\":");
  g_json_buf.append(std::to_string(hdr ? hdr->n_buckets : 0u));
  g_json_buf.append(",\"baseBytes\":");
  g_json_buf.append(std::to_string(h->base_bytes));
  g_json_buf.append(",\"deltaBytes\":");
  g_json_buf.append(std::to_string(h->delta_bytes));
  g_json_buf.append(",\"digest\":\"");
  g_json_buf.append(hex);
  g_json_buf.append("\"}");
  return g_json_buf.c_str();
}

SPN_WASM_API void* spn_wasm_router_create(
    const void* table_handle,
    double alpha,
    float audit_rate,
    uint32_t min_outcomes,
    uint32_t min_direct_shots,
    uint32_t gate_mode) {
  g_err_buf.clear();
  const auto* th = static_cast<const WasmTableHandle*>(table_handle);
  if (!th || !th->table) {
    g_err_buf = "spn_wasm_router_create: null table";
    return nullptr;
  }
  Router::Options opt;
  opt.alpha = (alpha > 0.0 && alpha < 1.0) ? alpha : 0.02;
  opt.audit_rate = (audit_rate >= 0.0f && audit_rate <= 1.0f) ? audit_rate : 0.0f;
  opt.min_outcomes = min_outcomes > 0 ? min_outcomes : 20u;
  opt.min_direct_shots = min_direct_shots;
  opt.calibration.min_radius = 0.30f;
  opt.calibration.energy_share = 0.45f;
  opt.calibration.eps = 0.15;
  if (gate_mode <= uint32_t(ScopeGate::kBonferroniDual)) opt.scope_gate = ScopeGate(gate_mode);
  return new WasmRouterHandle(th->table, opt);
}

SPN_WASM_API void spn_wasm_router_destroy(void* handle) {
  delete static_cast<WasmRouterHandle*>(handle);
}

/// Bulk-registers tools separated by '\n'. Each line is:
///   tool_key \t flags \t converse_of \t is_json \t text_or_schema
SPN_WASM_API const char* spn_wasm_router_register_batch_json(void* handle, const char* specs_tsv) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  g_json_buf.clear();
  if (!h || !specs_tsv) {
    g_json_buf = "{\"ok\":false,\"error\":\"invalid arguments\"}";
    return g_json_buf.c_str();
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::string> keys, texts;
  std::vector<Router::BatchRouteSpec> specs;

  const char* p = specs_tsv;
  while (*p) {
    const char* line_end = std::strchr(p, '\n');
    const size_t line_len = line_end ? size_t(line_end - p) : std::strlen(p);
    if (line_len > 0) {
      const char* t1 = static_cast<const char*>(std::memchr(p, '\t', line_len));
      const char* t2 = t1 ? static_cast<const char*>(std::memchr(t1 + 1, '\t', size_t(p + line_len - (t1 + 1)))) : nullptr;
      const char* t3 = t2 ? static_cast<const char*>(std::memchr(t2 + 1, '\t', size_t(p + line_len - (t2 + 1)))) : nullptr;
      const char* t4 = t3 ? static_cast<const char*>(std::memchr(t3 + 1, '\t', size_t(p + line_len - (t3 + 1)))) : nullptr;
      if (!t4) {
        g_json_buf = "{\"ok\":false,\"error\":\"malformed TSV line\"}";
        return g_json_buf.c_str();
      }
      keys.emplace_back(p, size_t(t1 - p));
      const uint32_t flags = uint32_t(std::strtoul(t1 + 1, nullptr, 10));
      const int32_t conv = int32_t(std::strtol(t2 + 1, nullptr, 10));
      const uint32_t is_json = uint32_t(std::strtoul(t3 + 1, nullptr, 10));
      texts.emplace_back(t4 + 1, size_t(p + line_len - (t4 + 1)));
      Router::BatchRouteSpec sp;
      sp.info = {flags, conv};
      sp.is_json = is_json;
      specs.push_back(sp);
    }
    if (!line_end) break;
    p = line_end + 1;
  }
  for (size_t i = 0; i < specs.size(); ++i) {
    specs[i].text = texts[i].data();
    specs[i].len = texts[i].size();
  }
  std::vector<uint32_t> out_tools(specs.size(), 0);
  std::vector<uint64_t> out_eids(specs.size(), 0);
  const Status st = h->router->register_routes_batch(specs.data(), specs.size(), out_tools.data(), out_eids.data());
  if (st != Status::kOk) {
    set_status_err("register_routes_batch", st);
    g_json_buf = "{\"ok\":false,\"error\":";
    json_escape_append(g_json_buf, g_err_buf.data(), g_err_buf.size());
    g_json_buf.push_back('}');
    return g_json_buf.c_str();
  }
  for (size_t i = 0; i < specs.size(); ++i) {
    const uint32_t tid = out_tools[i];
    if (tid >= h->tool_keys.size()) h->tool_keys.resize(size_t(tid) + 1);
    h->tool_keys[tid] = keys[i];
  }
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  g_json_buf.append("{\"ok\":true,\"elapsedUs\":");
  json_f64_append(g_json_buf, us, 1);
  g_json_buf.append(",\"tools\":[");
  for (size_t i = 0; i < specs.size(); ++i) {
    if (i > 0) g_json_buf.push_back(',');
    g_json_buf.append("{\"id\":");
    g_json_buf.append(std::to_string(out_tools[i]));
    g_json_buf.append(",\"exampleId\":");
    g_json_buf.append(std::to_string(uint32_t(out_eids[i])));
    g_json_buf.append(",\"key\":");
    json_escape_append(g_json_buf, keys[i].data(), keys[i].size());
    g_json_buf.push_back('}');
  }
  g_json_buf.append("]}");
  return g_json_buf.c_str();
}

SPN_WASM_API const char* spn_wasm_router_learn_json(void* handle, uint32_t tool_id, const char* text, int32_t defer_solve) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  g_json_buf.clear();
  if (!h || !text) {
    g_json_buf = "{\"ok\":false,\"error\":\"invalid arguments\"}";
    return g_json_buf.c_str();
  }
  const auto t0 = std::chrono::steady_clock::now();
  uint64_t eid = 0;
  const size_t len = std::strlen(text);
  const Status st = defer_solve ? h->router->append(text, len, tool_id, &eid)
                                : h->router->learn(text, len, tool_id, &eid);
  if (st != Status::kOk) {
    set_status_err("learn", st);
    g_json_buf = "{\"ok\":false,\"error\":";
    json_escape_append(g_json_buf, g_err_buf.data(), g_err_buf.size());
    g_json_buf.push_back('}');
    return g_json_buf.c_str();
  }
  if (!defer_solve && h->shadow_on) h->router->enable_lexical_shadow();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  g_json_buf.append("{\"ok\":true,\"exampleId\":");
  g_json_buf.append(std::to_string(uint32_t(eid)));
  g_json_buf.append(",\"elapsedUs\":");
  json_f64_append(g_json_buf, us, 1);
  g_json_buf.append(",\"totalExamples\":");
  g_json_buf.append(std::to_string(h->router->head().examples()));
  g_json_buf.push_back('}');
  return g_json_buf.c_str();
}

SPN_WASM_API const char* spn_wasm_router_unlearn_json(void* handle, uint32_t example_id) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  g_json_buf.clear();
  if (!h) {
    g_json_buf = "{\"ok\":false,\"error\":\"null router\"}";
    return g_json_buf.c_str();
  }
  const auto t0 = std::chrono::steady_clock::now();
  const Status st = h->router->unlearn(uint64_t(example_id));
  if (st != Status::kOk) {
    set_status_err("unlearn", st);
    g_json_buf = "{\"ok\":false,\"error\":";
    json_escape_append(g_json_buf, g_err_buf.data(), g_err_buf.size());
    g_json_buf.push_back('}');
    return g_json_buf.c_str();
  }
  const auto rep = h->router->compact(1e-4f);
  if (h->shadow_on) h->router->enable_lexical_shadow();
  h->router->calibrate();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  g_json_buf.append("{\"ok\":true,\"elapsedUs\":");
  json_f64_append(g_json_buf, us, 1);
  g_json_buf.append(",\"certificate\":");
  json_sci_append(g_json_buf, rep.certificate);
  g_json_buf.append(",\"iterations\":");
  g_json_buf.append(std::to_string(rep.iterations));
  g_json_buf.append(",\"totalExamples\":");
  g_json_buf.append(std::to_string(h->router->head().examples()));
  g_json_buf.push_back('}');
  return g_json_buf.c_str();
}

SPN_WASM_API const char* spn_wasm_router_compact_json(void* handle, float rel_tol, int32_t recalibrate) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  g_json_buf.clear();
  if (!h) {
    g_json_buf = "{\"ok\":false,\"error\":\"null router\"}";
    return g_json_buf.c_str();
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto rep = h->router->compact(rel_tol > 0.f ? rel_tol : 1e-4f);
  if (h->shadow_on) h->router->enable_lexical_shadow();
  if (recalibrate) h->router->calibrate();
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  g_json_buf.append("{\"ok\":true,\"elapsedUs\":");
  json_f64_append(g_json_buf, us, 1);
  g_json_buf.append(",\"certificate\":");
  json_sci_append(g_json_buf, rep.certificate);
  g_json_buf.append(",\"iterations\":");
  g_json_buf.append(std::to_string(rep.iterations));
  g_json_buf.append(",\"converged\":");
  g_json_buf.append(rep.converged ? "true" : "false");
  g_json_buf.append(",\"totalExamples\":");
  g_json_buf.append(std::to_string(h->router->head().examples()));
  g_json_buf.push_back('}');
  return g_json_buf.c_str();
}

SPN_WASM_API int32_t spn_wasm_router_set_lexical_shadow(void* handle, int32_t enabled, float lambda_weight) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  if (!h) return -1;
  if (enabled) {
    LexicalShadowOptions opt;
    if (lambda_weight > 0.f) opt.lambda = lambda_weight;
    h->router->enable_lexical_shadow({}, opt);
    h->shadow_on = true;
  } else {
    h->router->disable_lexical_shadow();
    h->shadow_on = false;
  }
  return 0;
}

SPN_WASM_API int32_t spn_wasm_router_set_scope_gate(void* handle, uint32_t gate_mode, int32_t recalibrate) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  if (!h || gate_mode > uint32_t(ScopeGate::kBonferroniDual)) return -1;
  const Status st = h->router->set_scope_gate(ScopeGate(gate_mode));
  if (st != Status::kOk) return -1;
  if (recalibrate) h->router->calibrate();
  return 0;
}

SPN_WASM_API int32_t spn_wasm_router_calibrate(void* handle) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  if (!h) return -1;
  h->router->calibrate();
  return 0;
}

/// Calibrates scope & shortlist quantiles on heldout TSV lines (`gold_tool_id \t query_text`).
SPN_WASM_API int32_t spn_wasm_router_calibrate_heldout_tsv(
    void* handle, const char* heldout_tsv, double eps_set, double eps_scope) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  if (!h || !heldout_tsv) return -1;
  std::vector<uint32_t> golds;
  std::vector<std::string> texts;
  const char* p = heldout_tsv;
  while (*p) {
    const char* le = std::strchr(p, '\n');
    const size_t ll = le ? size_t(le - p) : std::strlen(p);
    if (ll > 0) {
      const char* tab = static_cast<const char*>(std::memchr(p, '\t', ll));
      if (!tab) return -1;
      golds.push_back(uint32_t(std::strtoul(p, nullptr, 10)));
      texts.emplace_back(tab + 1, size_t(p + ll - (tab + 1)));
    }
    if (!le) break;
    p = le + 1;
  }
  if (texts.empty()) return -1;
  std::vector<Router::HeldoutTextQuery> hq(texts.size());
  for (size_t i = 0; i < texts.size(); ++i) {
    hq[i] = {texts[i].data(), texts[i].size(), &golds[i], 1u};
  }
  return h->router->calibrate_heldout(hq.data(), hq.size(), eps_set, eps_scope) == Status::kOk ? 0 : -1;
}

/// Feeds audited outcomes into RiskController so production-warmed gateways can execute safe DIRECT calls immediately.
SPN_WASM_API int32_t spn_wasm_router_seed_risk_audit(
    void* handle, uint32_t n_correct, float correct_conf, uint32_t n_wrong, float wrong_conf) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  if (!h) return -1;
  Decision dummy{};
  dummy.calibration = 1;
  dummy.confidence = std::min(std::max(correct_conf, 0.f), 1.f);
  for (uint32_t i = 0; i < n_correct; ++i) h->router->record_outcome(dummy, true);
  dummy.confidence = std::min(std::max(wrong_conf, 0.f), 1.f);
  for (uint32_t i = 0; i < n_wrong; ++i) h->router->record_outcome(dummy, false);
  return 0;
}

/// Executes hot-path routing + full catalog ranking + multi-clause inspection in one zero-chatter call.
SPN_WASM_API const char* spn_wasm_router_route_json(void* handle, const char* text) {
  auto* h = static_cast<WasmRouterHandle*>(handle);
  g_json_buf.clear();
  if (!h || !text) {
    g_json_buf = "{\"ok\":false}";
    return g_json_buf.c_str();
  }
  const size_t len = std::strlen(text);
  Decision dec{};
  const auto t0 = std::chrono::steady_clock::now();
  h->router->route(text, len, h->scratch, &dec);
  const double route_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

  // Also gather full ranked logits across all routable tools for visual probability bars.
  uint32_t rank_ids[32];
  float rank_logits[32];
  const size_t n_ranked = h->router->rank(text, len, h->scratch, rank_ids, rank_logits, 32);
  float rank_probs[32] = {0.f};
  if (n_ranked > 0) {
    float mx = rank_logits[0];
    for (size_t i = 1; i < n_ranked; ++i) if (rank_logits[i] > mx) mx = rank_logits[i];
    double sum = 0.0;
    for (size_t i = 0; i < n_ranked; ++i) {
      rank_probs[i] = std::exp((rank_logits[i] - mx) / kTemperature);
      sum += rank_probs[i];
    }
    const float inv = sum > 0.0 ? float(1.0 / sum) : 0.f;
    for (size_t i = 0; i < n_ranked; ++i) rank_probs[i] *= inv;
  }

  // Also evaluate multi-clause splits and union shortlist.
  TextSpan spans[kMaxClauses];
  const uint32_t n_spans = split_clauses(text, len, spans);
  uint32_t cl_ids[kMaxShortlist];
  float cl_probs[kMaxShortlist];
  bool cl_abstained = false;
  float cl_emax = 0.f;
  const size_t n_cl = h->router->route_clauses(
      text, len, h->scratch, cl_ids, cl_probs, kMaxShortlist, &cl_abstained, &cl_emax);

  const Policy& pol = h->router->policy();
  const auto key_of = [&](uint32_t tid) -> const std::string& {
    static const std::string kEmpty;
    return tid < h->tool_keys.size() ? h->tool_keys[tid] : kEmpty;
  };

  g_json_buf.reserve(2048);
  g_json_buf.append("{\"ok\":true,\"action\":\"");
  g_json_buf.append(action_name(dec.action));
  g_json_buf.append("\",\"flags\":");
  g_json_buf.append(std::to_string(dec.flags));
  g_json_buf.append(",\"routeUs\":");
  json_f64_append(g_json_buf, route_us, 2);
  g_json_buf.append(",\"p1\":");
  json_f64_append(g_json_buf, dec.p1, 5);
  g_json_buf.append(",\"confidence\":");
  json_f64_append(g_json_buf, dec.confidence, 5);
  g_json_buf.append(",\"energy\":");
  json_f64_append(g_json_buf, dec.energy, 4);
  g_json_buf.append(",\"radius\":");
  json_f64_append(g_json_buf, dec.radius, 4);
  g_json_buf.append(",\"hits\":");
  g_json_buf.append(std::to_string(h->scratch.z.hits));
  g_json_buf.append(",\"features\":");
  g_json_buf.append(std::to_string(h->scratch.z.features));
  g_json_buf.append(",\"shadowActive\":");
  g_json_buf.append(h->router->shadow_active() ? "true" : "false");
  g_json_buf.append(",\"totalTools\":");
  g_json_buf.append(std::to_string(h->router->head().classes()));
  g_json_buf.append(",\"totalExamples\":");
  g_json_buf.append(std::to_string(h->router->head().examples()));

  g_json_buf.append(",\"policy\":{\"gateMode\":\"");
  g_json_buf.append(gate_name(pol.gate_mode));
  g_json_buf.append("\",\"energyMin\":");
  json_f64_append(g_json_buf, pol.energy_min, 4);
  g_json_buf.append(",\"protoMin\":");
  json_f64_append(g_json_buf, pol.proto_min, 4);
  g_json_buf.append(",\"directAbove\":");
  json_f64_append(g_json_buf, pol.direct_above, 4);
  g_json_buf.append(",\"calibrated\":");
  g_json_buf.append(pol.calibrated ? "true" : "false");
  g_json_buf.push_back('}');

  g_json_buf.append(",\"shortlist\":[");
  for (uint32_t i = 0; i < dec.n_tools; ++i) {
    if (i > 0) g_json_buf.push_back(',');
    const uint32_t tid = dec.tools[i];
    const std::string& k = key_of(tid);
    g_json_buf.append("{\"id\":");
    g_json_buf.append(std::to_string(tid));
    g_json_buf.append(",\"key\":");
    json_escape_append(g_json_buf, k.data(), k.size());
    g_json_buf.append(",\"prob\":");
    json_f64_append(g_json_buf, dec.probs[i], 5);
    g_json_buf.push_back('}');
  }
  g_json_buf.push_back(']');

  g_json_buf.append(",\"ranked\":[");
  for (size_t i = 0; i < n_ranked; ++i) {
    if (i > 0) g_json_buf.push_back(',');
    const uint32_t tid = rank_ids[i];
    const std::string& k = key_of(tid);
    bool in_sl = false;
    for (uint32_t j = 0; j < dec.n_tools; ++j) if (dec.tools[j] == tid) { in_sl = true; break; }
    g_json_buf.append("{\"id\":");
    g_json_buf.append(std::to_string(tid));
    g_json_buf.append(",\"key\":");
    json_escape_append(g_json_buf, k.data(), k.size());
    g_json_buf.append(",\"logit\":");
    json_f64_append(g_json_buf, rank_logits[i], 4);
    g_json_buf.append(",\"prob\":");
    json_f64_append(g_json_buf, rank_probs[i], 5);
    g_json_buf.append(",\"selected\":");
    g_json_buf.append((dec.action != uint32_t(Action::kAbstain) && in_sl) ? "true" : "false");
    g_json_buf.push_back('}');
  }
  g_json_buf.push_back(']');

  g_json_buf.append(",\"clauses\":{\"abstained\":");
  g_json_buf.append(cl_abstained ? "true" : "false");
  g_json_buf.append(",\"energyMax\":");
  json_f64_append(g_json_buf, cl_emax, 4);
  g_json_buf.append(",\"spans\":[");
  // If split_clauses found sub-clauses (n_spans > 1), emit spans[1..n_spans-1]; else emit spans[0].
  const uint32_t sp_start = n_spans > 1 ? 1u : 0u;
  for (uint32_t i = sp_start; i < n_spans; ++i) {
    if (i > sp_start) g_json_buf.push_back(',');
    json_escape_append(g_json_buf, text + spans[i].off, spans[i].len);
  }
  g_json_buf.append("],\"tools\":[");
  for (size_t i = 0; i < n_cl; ++i) {
    if (i > 0) g_json_buf.push_back(',');
    const uint32_t tid = cl_ids[i];
    const std::string& k = key_of(tid);
    g_json_buf.append("{\"id\":");
    g_json_buf.append(std::to_string(tid));
    g_json_buf.append(",\"key\":");
    json_escape_append(g_json_buf, k.data(), k.size());
    g_json_buf.append(",\"maxProb\":");
    json_f64_append(g_json_buf, cl_probs[i], 5);
    g_json_buf.push_back('}');
  }
  g_json_buf.append("]}}");
  return g_json_buf.c_str();
}

}  // extern "C"
