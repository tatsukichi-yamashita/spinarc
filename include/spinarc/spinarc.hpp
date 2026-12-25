// Spinarc v1.0: maps an utterance to DIRECT / SHORTLIST / ABSTAIN over a set of tools. C++17, no dependencies.
//
//   auto table = spinarc::Table::open("base.spnx", "tenant.spnd", &status);
//   spinarc::Router router(table);
//   uint32_t tool;  router.register_route("Move money between two accounts", 31, {}, &tool);
//   router.learn("send 200 to savings", 19, tool, &example_id);
//   router.compact();  router.calibrate();
//   spinarc::Decision d;  router.route(text, len, scratch, &d);     // any thread, one RouteScratch each, no allocation
//
// One writer thread calls the non-const functions; any number of threads call route().
#pragma once
#include <cctype>
#include "shadow.hpp"

namespace spinarc {

enum class Action : uint32_t { kAbstain = 0, kShortlist = 1, kDirect = 2 };

/// Why the action is not DIRECT, or what the caller should know.
enum : uint32_t {
  kFlagNoEvidence = 1u << 0,      // no feature of the text is in the table
  kFlagNoTools = 1u << 1,
  kFlagOutOfScope = 1u << 2,      // per-query excess energy or radius below the gate
  kFlagLowConfidence = 1u << 3,   // confidence not above the risk-controlled threshold
  kFlagWarmup = 1u << 4,          // too few labelled outcomes: nothing runs directly yet
  kFlagAudited = 1u << 5,         // escalated at random so that the thresholds stay honest
  kFlagNegation = 1u << 6,        // the text tells us not to do something
  kFlagArgsUnresolved = 1u << 7,  // two arguments could be swapped, or the converse tool fits as well
  kFlagYoungTool = 1u << 8,
  kFlagUncalibrated = 1u << 9,
  kFlagListCut = 1u << 10,        // more tools qualified than fit: offer the whole catalogue instead
  kFlagTextCut = 1u << 11,
  kFlagWeakScope = 1u << 12,      // the scope gate could not judge this text well: see calibrate() in gate.hpp, or only one tool
};

/// Plain data, same layout as `spn_decision` in spinarc.h.
struct Decision {
  uint32_t action;       // Action
  uint32_t flags;
  uint32_t n_tools;      // tools[0] is the best one; DIRECT always has exactly one
  uint32_t calibration;  // 1: a label for this query may be reported through record_outcome()
  uint64_t epoch;        // version of the head that decided
  float confidence;      // p1, or 0 if a guard forbids running the tool directly
  float p1, energy, radius;
  float probs[kMaxShortlist];
  uint16_t tools[kMaxShortlist];  // indices in registration order
};
static_assert(std::is_trivially_copyable<Decision>::value && sizeof(Decision) == 136, "Decision layout");

constexpr uint32_t kSameTypeArgs = 1u;  // RouteInfo::flags: the tool takes two arguments that could be swapped
constexpr uint32_t kRequiresArgs = 2u;  // RouteInfo::flags: parameterized/state-mutating tool; never bypass LLM via DIRECT
struct RouteInfo {
  uint32_t flags = 0;
  int32_t converse_of = -1;  // e.g. request_money <-> send_money; the link is mutual, one partner per tool
};

// ---- text of an OpenAI / MCP tool schema ---------------------------------------------------------------------------------

/// Which parts of a schema extract_schema_text() writes, joined with ". " in the order of the document.
enum : uint32_t {
  kSchemaTool = 1u << 0,    // name and description of the tool
  kSchemaParams = 1u << 1,  // names of all parameters, nested ones included
  kSchemaEnums = 1u << 2,   // string values of "enum" and "const"
  kSchemaDefault = kSchemaTool | kSchemaEnums,
};

namespace detail {
/// Walks a JSON document once, without recursion or allocation, and writes the parts of a tool schema that say what the tool
/// is for. Never reads outside [json, json + len); broken documents give whatever was readable.
class SchemaReader {
 public:
  SchemaReader(const char* json, size_t len, uint32_t parts, char* out, size_t cap) noexcept
      : j_(json), len_(len), parts_(parts), out_(out), cap_(cap) {}

  size_t run() noexcept {
    bool key_next = false;
    while (i_ < len_) {
      const char c = j_[i_];
      if (c == '{' || c == '[') {
        ++i_;
        open(c == '{' ? (pending_ == kParamsArray ? kOther : pending_) : pending_ == kEnum ? kEnum : pending_ == kParamsArray ? kProperties : kOther);
        key_next = c == '{';
      } else if (c == '}' || c == ']') {
        ++i_;
        if (depth_ > 0) --depth_;
        update_params();
        key_next = false;
        pending_ = kOther;
      } else if (c == ',') {
        ++i_;
        key_next = depth_ == 0 || !in_array_[level()];
        pending_ = kOther;
      } else if (c != '"') {
        ++i_;  // white space, ':', numbers, literals
      } else if (key_next) {
        key_next = false;
        char key[16];
        const bool names_params = depth_ > 0 && kind_[level()] == kProperties;
        begin(names_params && (parts_ & kSchemaParams));
        const size_t n = string(names_params ? kIdentifier : kSilent, key, sizeof key);
        const auto is = [&](const char* s) { return n == std::strlen(s) && std::memcmp(key, s, n) == 0; };
        pending_ = names_params ? kOther : is("properties") ? kProperties : is("parameters") ? kParamsArray : is("enum") || is("const") ? kEnum
                 : params_ == 0 && is("name") ? kName : params_ == 0 && is("description") ? kDescription : kOther;
      } else {
        const Kind what = depth_ > 0 && in_array_[level()] ? kind_[level()] : pending_;
        const bool tool = what == kName || what == kDescription;
        begin((tool && (parts_ & kSchemaTool)) || (what == kEnum && (parts_ & kSchemaEnums) && ++enums_ <= kMaxEnums));
        string(what == kDescription ? kText : kIdentifier, nullptr, 0);
        if (!in_array_[level()]) pending_ = kOther;
      }
    }
    if (out_ && cap_ > 0) {
      size_t end = std::min(n_, cap_ - 1);
      if (n_ >= cap_) while (end > 0 && (uint8_t(out_[end]) & 0xC0) == 0x80) --end;  // never half a character
      out_[end] = 0;
    }
    return n_;
  }

 private:
  enum Kind : uint8_t { kOther, kProperties, kParamsArray, kEnum, kName, kDescription };
  enum Style { kSilent, kIdentifier, kText };
  static constexpr uint32_t kMaxDepth = 64, kMaxEnums = 48;

  uint32_t level() const noexcept { return std::min(depth_, kMaxDepth) - (depth_ > 0); }
  void update_params() noexcept {
    params_ = 0;
    const uint32_t lim = std::min(depth_, kMaxDepth);
    for (uint32_t d = 0; d < lim; ++d) params_ += kind_[d] == kProperties;
  }
  void open(Kind k) noexcept {
    ++depth_;
    pending_ = kOther;
    if (depth_ > kMaxDepth) return;  // the levels below share the last entry
    kind_[level()] = k;
    in_array_[level()] = j_[i_ - 1] == '[';
    update_params();
  }
  /// Starts a part. What follows is written only if `wanted`.
  void begin(bool wanted) noexcept { muted_ = !wanted; fresh_ = true; }
  void put(char c) noexcept {
    if (muted_) return;
    const bool space = uint8_t(c) <= ' ';
    if (space && (fresh_ || last_ == ' ')) return;
    if (fresh_ && n_ > 0 && last_ != ' ') { if (last_ != '.') raw('.'); raw(' '); }
    fresh_ = false;
    raw(space ? ' ' : c);
  }
  void raw(char c) noexcept {
    if (out_ && n_ < cap_) out_[n_] = c;
    ++n_;
    last_ = c;
  }
  void utf8(uint32_t c) noexcept {
    if (c < 0x80) { put(char(c)); return; }
    if (c >= 0x10000) { put(char(0xF0 | c >> 18)); put(char(0x80 | (c >> 12 & 0x3F))); }
    else if (c >= 0x800) put(char(0xE0 | c >> 12));
    if (c >= 0x800) put(char(0x80 | (c >> 6 & 0x3F)));
    else put(char(0xC0 | c >> 6));
    put(char(0x80 | (c & 0x3F)));
  }
  /// Four hex digits at `at`, or ~0.
  uint32_t hex4(size_t at) const noexcept {
    if (at + 4 > len_) return ~0u;
    uint32_t v = 0;
    for (size_t k = at; k < at + 4; ++k) {
      const uint32_t c = uint8_t(j_[k]), low = (c | 32u) - 'a';
      if (c - '0' > 9u && low > 5u) return ~0u;
      v = v << 4 | (c - '0' <= 9u ? c - '0' : low + 10u);
    }
    return v;
  }
  /// Reads the string that starts at the quote under the cursor and writes it. The first bytes also go to `key`.
  size_t string(Style style, char* key, size_t key_cap) noexcept {
    size_t n = 0;
    char before = 0;
    ++i_;
    while (i_ < len_ && j_[i_] != '"') {
      char c = j_[i_++];
      if (c == '\\') {
        if (i_ >= len_) break;
        c = j_[i_++];
        if (c == 'u') {
          uint32_t u = hex4(i_);
          if (u == ~0u) {  // broken escape: drop it with the digits it has
            while (i_ < len_ && std::isxdigit(uint8_t(j_[i_]))) ++i_;
            continue;
          }
          i_ += 4;
          if (u - 0xD800u < 0x400u && i_ + 2 <= len_ && j_[i_] == '\\' && j_[i_ + 1] == 'u') {
            const uint32_t v = hex4(i_ + 2);
            if (v - 0xDC00u < 0x400u) { u = 0x10000u + ((u - 0xD800u) << 10) + (v - 0xDC00u); i_ += 6; }
          }
          if (u - 0xD800u < 0x800u) u = ' ';  // half a surrogate pair is no character
          if (style != kSilent) utf8(u);
          if (n < key_cap) key[n] = u < 0x80 ? char(u) : char(0x7F);
          ++n;
          before = 0;
          continue;
        }
        if (c == 'n' || c == 'r' || c == 't' || c == 'b' || c == 'f') c = ' ';
      }
      if (n < key_cap) key[n] = c;
      ++n;
      if (style == kIdentifier) {
        const auto upper = [](char x) { return x >= 'A' && x <= 'Z'; };
        const auto lower = [](char x) { return x >= 'a' && x <= 'z'; };
        if (c == '_' || c == '-' || c == '.' || c == '/' || c == ':') { before = 0; put(' '); continue; }
        // getHTTPStatus -> get HTTP Status
        if (upper(c) && (lower(before) || (upper(before) && i_ < len_ && lower(j_[i_])))) put(' ');
      }
      if (style != kSilent) put(c);
      before = c;
    }
    ++i_;
    if (i_ > len_) i_ = len_;
    return n;
  }

  const char* j_;
  size_t len_, i_ = 0;
  uint32_t parts_;
  char* out_;
  size_t cap_, n_ = 0;
  char last_ = 0;
  bool muted_ = true, fresh_ = true;
  uint32_t depth_ = 0, params_ = 0, enums_ = 0;  // params_: "properties" objects around the cursor
  Kind pending_ = kOther, kind_[kMaxDepth] = {kOther};
  bool in_array_[kMaxDepth] = {false};
};
}  // namespace detail

/// Turns a serialised OpenAI or MCP tool schema into text worth embedding: "tool name. description. enum values". Keywords
/// such as "type" are left out, and so are the parameter names unless asked for: "confirmation_flag" or "limit" say little
/// about a tool and dilute discriminative tool terms across schemas that share generic argument identifiers.
/// Handles nested objects, arrays of objects, all JSON escapes, and damaged input. Returns the full length without the
/// terminating zero, as snprintf does; writes at most `cap` bytes including the zero, and never cuts a character in half.
/// No allocation.
inline size_t extract_schema_text(const char* json, size_t len, char* out, size_t cap, uint32_t parts = kSchemaDefault) noexcept {
  if (out && cap) out[0] = 0;
  if (!json) return 0;
  return detail::SchemaReader(json, len, parts, out, out ? cap : 0).run();
}

/// A base table and, optionally, a tenant delta. Immutable; share one instance between routers.
class Table {
 public:
  /// An empty `delta` means: no delta. To use a delta file, check that Blob::open() found it, or call open() below.
  static std::shared_ptr<const Table> make(std::shared_ptr<const Blob> base, Blob delta, Status* status) {
    auto t = std::make_shared<Table>();
    t->base_ = std::move(base);
    t->delta_ = std::move(delta);
    Status st = t->base_ ? parse_base(t->base_->data(), t->base_->size(), &t->b_) : Status::kNotFound;
    if (st == Status::kOk && t->b_.header->scanner_id != kScannerId) st = Status::kUnsupported;
    if (st == Status::kOk) t->view_ = make_view(t->b_);
    if (st == Status::kOk && t->delta_) {
      DeltaTable d;
      st = parse_delta(t->delta_.data(), t->delta_.size(), t->b_, &d);
      if (st == Status::kOk) t->view_ = make_view(t->b_, d);
      if (st == Status::kOk) t->digest_ = d.header->content_digest;
    } else if (st == Status::kOk) {
      t->digest_ = t->b_.digest();
    }
    if (status) *status = st;
    return st == Status::kOk ? t : nullptr;
  }
  /// `delta_path` may be null. To share one mapped base between tenants, use make() with the same Blob.
  static std::shared_ptr<const Table> open(const char* base_path, const char* delta_path, Status* status) {
    auto base = std::make_shared<Blob>(Blob::open(base_path));
    Blob delta;
    if (delta_path) delta = Blob::open(delta_path);
    if (!*base || (delta_path && !delta)) { if (status) *status = Status::kNotFound; return nullptr; }
    return make(std::move(base), std::move(delta), status);
  }
  const TableView& view() const noexcept { return view_; }
  const BaseTable& base() const noexcept { return b_; }
  uint64_t digest() const noexcept { return digest_; }  // vectors are comparable only under the same digest

 private:
  std::shared_ptr<const Blob> base_;
  Blob delta_;
  BaseTable b_;
  TableView view_;
  uint64_t digest_ = 0;
};

/// All memory one routing thread needs (about 92 KB).
struct RouteScratch {
  explicit RouteScratch(uint64_t audit_seed = 1) : rng(finish(audit_seed)) {}
  RouteScratch(RouteScratch&&) noexcept = default;
  RouteScratch& operator=(RouteScratch&&) noexcept = default;
  RouteScratch(const RouteScratch& o) : encoder(o.encoder), z(o.z), part(o.part), rng(o.rng) {
    std::memcpy(logits, o.logits, sizeof logits);
    std::memcpy(probs, o.probs, sizeof probs);
    std::memcpy(pmax, o.pmax, sizeof pmax);
  }
  RouteScratch& operator=(const RouteScratch& o) {
    if (this != &o) {
      encoder = o.encoder; z = o.z; part = o.part; rng = o.rng;
      std::memcpy(logits, o.logits, sizeof logits);
      std::memcpy(probs, o.probs, sizeof probs);
      std::memcpy(pmax, o.pmax, sizeof pmax);
      shadow.reset();
    }
    return *this;
  }
  ShadowScratch& ensure_shadow() noexcept {
    if (!shadow) shadow.reset(new (std::nothrow) ShadowScratch);
    return *shadow;
  }
  Scratch encoder;
  Encoding z, part;
  float logits[kMaxClasses], probs[kMaxClasses], pmax[kMaxClasses];
  uint64_t rng;  // decides which queries are audited; give every thread its own unpredictable seed
  std::unique_ptr<ShadowScratch> shadow;  // null while Shadow Residual is disabled (0 bytes overhead)
};

class Router {
 public:
  struct Options {
    double alpha = 0.02;          // accepted rate of wrong direct runs, as a share of all traffic
    uint32_t min_outcomes = 100;  // labelled outcomes before anything runs directly (at least 1 / alpha - 1)
    float audit_rate = 0.05f;     // share of the traffic that is always escalated and labelled
    uint32_t min_direct_shots = 4;  // younger tools are never run directly
    ScopeGate scope_gate = ScopeGate::kEnergy;  // kEnergy, kPrototype, or kBonferroniDual
    CalibrationOptions calibration;
    LiveHead::Config head;
  };

  explicit Router(std::shared_ptr<const Table> table) : Router(std::move(table), Options()) {}
  Router(std::shared_ptr<const Table> table, const Options& opt)
      : table_(std::move(table)), opt_(opt), head_(table_->view().dim, opt.head), risk_(opt.alpha, opt.min_outcomes), scratch_(new RouteScratch) {
    policy_.audit_rate = opt.audit_rate >= 0.f ? std::min(opt.audit_rate, 1.f) : 1.f;  // NaN: escalate everything
    policy_.min_direct_shots = opt.min_direct_shots;
    policy_.gate_mode = uint32_t(opt.scope_gate);
    publish();
  }

  // ---- routing & embedding (any thread) ----

  /// Encodes UTF-8 text directly into a 256-D unit vector + pre-normalization radius using the base (+ delta) table.
  void encode_text(const char* text, size_t len, Scratch& s, Encoding* out) const noexcept {
    encode(table_->view(), text, len, s, out);
  }

  void route(const char* text, size_t len, RouteScratch& s, Decision* out) const noexcept {
    typename SnapshotCell<Published>::Guard snap(cell_);
    route_under(*snap, text, len, s, out);
  }

 private:
  struct Published;
  void route_under(const Published& pub, const char* text, size_t len, RouteScratch& s, Decision* out) const noexcept {
    Decision d;
    std::memset(&d, 0, sizeof d);
    encode(table_->view(), text, len, s.encoder, &s.z);
    d.radius = s.z.radius;
    if (s.z.truncated) d.flags |= kFlagTextCut;
    const Published* snap = &pub;
    const HeadSnapshot& h = snap->head;
    const Policy& p = snap->policy;
    d.epoch = snap->epoch;
    s.rng = finish(s.rng + 0x9E3779B97F4A7C15ull);
    const bool audited = double(s.rng >> 11) * 0x1p-53 < double(p.audit_rate);
    const bool warmup = !(p.direct_above < std::numeric_limits<float>::infinity());
    d.calibration = audited || warmup;
    const size_t k = h.routable.size();
    if (k == 0 || s.z.hits == 0) {
      d.flags |= k == 0 ? kFlagNoTools : kFlagNoEvidence;
      *out = d;
      return;
    }
    float max_proto = -2.f;
    h.logits(s.z.z, s.logits, scope_needs_proto(p) ? &max_proto : nullptr);
    if (snap->shadow) {
      if (ShadowScratch* ss = (s.shadow ? s.shadow.get() : (s.shadow.reset(new (std::nothrow) ShadowScratch), s.shadow.get())))
        snap->shadow->apply(text, len, s.z.z, k, *ss, s.logits, scope_needs_proto(p) ? &max_proto : nullptr);
    }
    const Scores sc = score(s.logits, k, s.z.radius, s.probs);
    d.p1 = sc.p1;
    d.energy = sc.energy;
    if (!p.calibrated) d.flags |= kFlagUncalibrated;
    if (k < 2 || (p.calibrated && p.weak_energy)) d.flags |= kFlagWeakScope;
    const Negation neg = find_negation(text, len);
    // A catalogue of one tool gives no contrast: p1 is 1 for any text. Offer it, never run it, never judge the scope.
    const bool outside = scope_rejects(p, k, sc.energy, max_proto);
    if (outside) {
      // "Don't A, B" lies between A and B and can look out of scope although neither half is. The halves decide.
      if (!neg.cut || !split_negated(*snap, text, len, neg, s, &d)) {
        d.flags |= kFlagOutOfScope;
        *out = d;
        return;
      }
    } else {
      list_tools(*snap, s.probs, sc.best, &d);
      const uint32_t top = h.routable[sc.best];
      const RouteInfo& info = snap->routes[top];
      if (h.shots[top] < p.min_direct_shots) d.flags |= kFlagYoungTool;
      if ((info.flags & (kSameTypeArgs | kRequiresArgs)) || info.converse_of >= 0) {
        d.flags |= kFlagArgsUnresolved;
        if (info.converse_of >= 0) add_tool(h, s.probs, uint32_t(info.converse_of), &d);
      }
      if (neg.cut) split_negated(*snap, text, len, neg, s, &d);
      if (neg.kind == Negation::kDirective) d.flags |= kFlagNegation;
    }
    const uint32_t blocks = kFlagYoungTool | kFlagArgsUnresolved | kFlagNegation | kFlagUncalibrated | kFlagTextCut;
    d.confidence = (d.flags & blocks) || k < 2 ? 0.f : sc.p1;
    if (warmup) d.flags |= kFlagWarmup;
    else if (!(d.confidence > p.direct_above)) d.flags |= kFlagLowConfidence;
    else if (audited) d.flags |= kFlagAudited;
    if (!(d.flags & (kFlagWarmup | kFlagLowConfidence | kFlagAudited))) {
      d.action = uint32_t(Action::kDirect);
      d.n_tools = 1;
      d.flags &= ~kFlagListCut;
      for (uint32_t i = 1; i < kMaxShortlist; ++i) { d.tools[i] = 0; d.probs[i] = 0.f; }
    } else {
      d.action = uint32_t(Action::kShortlist);
    }
    *out = d;
  }

 public:
  /// Ranks up to `max_out` routable tools by exact HeadSnapshot logits descending (ties broken by lower tool ID), zero heap.
  /// Returns 0 if the catalog has no routable tools, the query has zero lexical hits, or `max_out == 0`.
  size_t rank(const char* text, size_t len, RouteScratch& s, uint32_t* out_tools, float* out_logits, size_t max_out) const noexcept {
    if (max_out == 0 || !out_tools) return 0;
    encode(table_->view(), text, len, s.encoder, &s.z);
    if (s.z.hits == 0) return 0;
    typename SnapshotCell<Published>::Guard snap(cell_);
    const HeadSnapshot& h = snap->head;
    const size_t k = h.routable.size();
    if (k == 0) return 0;
    h.logits(s.z.z, s.logits);
    if (snap->shadow) {
      if (ShadowScratch* ss = (s.shadow ? s.shadow.get() : (s.shadow.reset(new (std::nothrow) ShadowScratch), s.shadow.get())))
        snap->shadow->apply(text, len, s.z.z, k, *ss, s.logits);
    }
    const size_t m = std::min(k, max_out);
    if (m == 1) {
      size_t best = 0;
      float best_l = s.logits[0];
      for (size_t i = 1; i < k; ++i)
        if (s.logits[i] > best_l) { best_l = s.logits[i]; best = i; }
      out_tools[0] = h.routable[best];
      if (out_logits) out_logits[0] = best_l;
      return 1;
    }
    if (m <= 32 && m * 4 < k) {
      float top_l[32];
      uint16_t top_i[32];
      size_t cur = 0;
      for (size_t i = 0; i < k; ++i) {
        const float li = s.logits[i];
        if (cur == m && !(li > top_l[m - 1])) continue;
        size_t pos = cur < m ? cur++ : (m - 1);
        while (pos > 0 && li > top_l[pos - 1]) {
          top_l[pos] = top_l[pos - 1];
          top_i[pos] = top_i[pos - 1];
          --pos;
        }
        top_l[pos] = li;
        top_i[pos] = uint16_t(i);
      }
      for (size_t i = 0; i < m; ++i) {
        out_tools[i] = h.routable[top_i[i]];
        if (out_logits) out_logits[i] = top_l[i];
      }
      return m;
    }
    uint16_t idx[kMaxClasses];
    for (size_t i = 0; i < k; ++i) idx[i] = uint16_t(i);
    const auto better = [&](uint16_t a, uint16_t b) {
      return s.logits[a] != s.logits[b] ? s.logits[a] > s.logits[b] : h.routable[a] < h.routable[b];
    };
    if (m < k) std::partial_sort(idx, idx + m, idx + k, better);
    else std::sort(idx, idx + k, better);
    for (size_t i = 0; i < m; ++i) {
      out_tools[i] = h.routable[idx[i]];
      if (out_logits) out_logits[i] = s.logits[idx[i]];
    }
    return m;
  }

  /// Multi-clause inclusion-preserving conformal routing for multi-tool agent gateways (Proposition 4).
  /// Evaluates up to `kMaxClauses` deterministic sub-clauses of `text[0..len)`, computes P_c^max(x) = max_s p_c(s) and
  /// E^max(x) = max_s E(s), checks scope (`E^max < energy_min` -> `*out_abstained = true`, returns 0), and emits all
  /// routable tools satisfying `1 - P_c^max(x) <= set_quantile[0]` (always including argmax P_c^max), sorted descending,
  /// up to `max_out`. Zero heap allocation.
  size_t route_clauses(const char* text, size_t len, RouteScratch& s, uint32_t* out_tools, float* out_probs,
                       size_t max_out, bool* out_abstained = nullptr, float* out_energy_max = nullptr) const noexcept {
    if (out_abstained) *out_abstained = false;
    if (out_energy_max) *out_energy_max = 0.f;
    if (max_out == 0 || !out_tools) return 0;
    typename SnapshotCell<Published>::Guard snap(cell_);
    const HeadSnapshot& h = snap->head;
    const Policy& p = snap->policy;
    const size_t k = h.routable.size();
    if (k == 0) {
      if (out_abstained) *out_abstained = true;
      return 0;
    }
    TextSpan spans[kMaxClauses];
    const uint32_t ns = split_clauses(text, len, spans);
    std::fill_n(s.pmax, k, 0.f);
    float emax = -1.f, pmax_cos = -2.f;
    uint32_t any_hits = 0;
    const bool need_proto = scope_needs_proto(p);
    for (uint32_t r = 0; r < ns; ++r) {
      encode(table_->view(), text + spans[r].off, spans[r].len, s.encoder, &s.z);
      if (s.z.hits == 0) continue;
      ++any_hits;
      float pcos = -2.f;
      h.logits(s.z.z, s.logits, need_proto ? &pcos : nullptr);
      if (snap->shadow) {
        if (ShadowScratch* ss = (s.shadow ? s.shadow.get() : (s.shadow.reset(new (std::nothrow) ShadowScratch), s.shadow.get())))
          snap->shadow->apply(text + spans[r].off, spans[r].len, s.z.z, k, *ss, s.logits, need_proto ? &pcos : nullptr);
      }
      const Scores sc = score(s.logits, k, s.z.radius, s.probs);
      if (sc.energy > emax) emax = sc.energy;
      if (pcos > pmax_cos) pmax_cos = pcos;
      for (size_t i = 0; i < k; ++i)
        if (s.probs[i] > s.pmax[i]) s.pmax[i] = s.probs[i];
    }
    if (out_energy_max) *out_energy_max = std::max(emax, 0.f);
    const float s_scope = any_hits == 0 ? -1.f : emax;
    if (scope_rejects(p, k, s_scope, any_hits == 0 ? -2.f : pmax_cos)) {
      if (out_abstained) *out_abstained = true;
      return 0;
    }
    if (any_hits == 0) {
      if (!p.calibrated) {
        if (out_abstained) *out_abstained = true;
        return 0;
      }
      // Inclusion-preserving zero-hit fallback when m == 0 or S_scope,(m) < 0 (weak_energy == 1)
      const size_t emit_n = std::min(k, max_out);
      for (size_t i = 0; i < emit_n; ++i) {
        out_tools[i] = h.routable[i];
        if (out_probs) out_probs[i] = 1.f / float(k);
      }
      return emit_n;
    }
    size_t best = 0;
    for (size_t i = 1; i < k; ++i)
      if (s.pmax[i] > s.pmax[best]) best = i;
    const float q_thr = p.calibrated ? p.set_quantile[0] : 1.f;
    uint16_t sel[kMaxClasses];
    size_t m = 0;
    sel[m++] = uint16_t(best);
    for (size_t i = 0; i < k; ++i)
      if (i != best && (1.f - s.pmax[i]) <= q_thr) sel[m++] = uint16_t(i);
    std::sort(sel, sel + m, [&](uint16_t a, uint16_t b) {
      return s.pmax[a] != s.pmax[b] ? s.pmax[a] > s.pmax[b] : h.routable[a] < h.routable[b];
    });
    const size_t emit_n = std::min(m, max_out);
    for (size_t i = 0; i < emit_n; ++i) {
      out_tools[i] = h.routable[sel[i]];
      if (out_probs) out_probs[i] = s.pmax[sel[i]];
    }
    return emit_n;
  }

  /// Routes n texts stored back to back: text i is utf8[offsets[i] .. offsets[i + 1]). Fails without writing anything if a
  /// pointer is null or the n + 1 offsets decrease somewhere.
  Status route_batch(const char* utf8, const uint32_t* offsets, size_t n, RouteScratch& s, Decision* out) const noexcept {
    if (!batch_ok(utf8, offsets, n, out)) return Status::kInvalidArgument;
    typename SnapshotCell<Published>::Guard snap(cell_);
    for (size_t i = 0; i < n; ++i) route_under(*snap, utf8 + offsets[i], offsets[i + 1] - offsets[i], s, out + i);
    return Status::kOk;
  }
  static bool batch_ok(const char* utf8, const uint32_t* offsets, size_t n, const void* out) noexcept {
    if (n && (!utf8 || !offsets || !out)) return false;
    for (size_t i = 0; i < n; ++i)
      if (offsets[i + 1] < offsets[i]) return false;
    return true;
  }

  // ---- lifecycle (one writer thread) ----

  /// Adds a tool. Its description becomes one ordinary example, so it can route from the first moment and be unlearned.
  /// Without a description (len = 0) the tool waits for its first example. On failure nothing has changed.
  Status register_route(const char* description, size_t len, const RouteInfo& info, uint32_t* tool, uint64_t* example_id = nullptr) {
    const int32_t other = info.converse_of;
    if (other < -1 || other >= int32_t(head_.classes())) return Status::kInvalidArgument;
    if (other >= 0 && (!head_.active(uint32_t(other)) || routes_[size_t(other)].converse_of >= 0)) return Status::kInvalidArgument;
    const Encoding& z = scratch_->z;
    if (len) {
      encode(table_->view(), description, len, scratch_->encoder, &scratch_->z);
      if (z.hits == 0) return Status::kInvalidArgument;
      if (head_.examples() >= kMaxExamples) return Status::kCapacity;
    }
    routes_.reserve(routes_.size() + 1);
    uint32_t c;
    Status st = head_.add_class(&c);
    if (st != Status::kOk) return st;
    routes_.push_back(info);
    if (other >= 0) routes_[size_t(other)].converse_of = int32_t(c);
    uint64_t id = 0;
    if (len) {
      st = head_.learn(z.z, z.radius, c, &id);
      if (st == Status::kOk) shadow_mgr_.add_support(id, c, description, len);
    }
    if (tool) *tool = c;
    if (example_id) *example_id = id;
    publish();
    return st;
  }

  /// Registers a tool from its OpenAI / MCP JSON schema: register_route() with what extract_schema_text() makes of it.
  Status register_route_json(const char* schema_json, size_t len, const RouteInfo& info, uint32_t* tool, uint64_t* example_id = nullptr) {
    char clean[2048];
    const size_t n = extract_schema_text(schema_json, len, clean, sizeof clean);
    if (n == 0) return Status::kInvalidArgument;
    return register_route(clean, std::min(n, sizeof(clean) - 1), info, tool, example_id);
  }

  struct BatchRouteSpec {
    const char* text = nullptr;  // description or JSON schema (if is_json != 0)
    size_t len = 0;
    RouteInfo info;
    uint32_t is_json = 0;
  };
  /// Bulk-registers `n` tools in O(K) setup + a single compact() & single publish() (100x+ faster for large catalogs).
  Status register_routes_batch(const BatchRouteSpec* specs, size_t n, uint32_t* out_tools = nullptr,
                               uint64_t* out_example_ids = nullptr, float compact_tol = 1e-3f) {
    if (n == 0) return Status::kOk;
    if (!specs) return Status::kInvalidArgument;
    if (head_.classes() + n > kMaxClasses || head_.examples() + n > kMaxExamples) return Status::kCapacity;
    const uint32_t dim = table_->view().dim;
    std::vector<float> Z_batch(n * dim, 0.f), R_batch(n, 0.f);
    std::vector<uint8_t> has_ex(n, 0);
    std::vector<std::string> norm_texts(n);
    char clean[2048];
    for (size_t i = 0; i < n; ++i) {
      const char* src = specs[i].text;
      size_t slen = specs[i].len;
      if (slen > 0 && !src) return Status::kInvalidArgument;
      if (specs[i].is_json) {
        if (!src || slen == 0) return Status::kInvalidArgument;
        const size_t cn = extract_schema_text(src, slen, clean, sizeof clean);
        if (cn == 0) return Status::kInvalidArgument;
        src = clean;
        slen = std::min(cn, sizeof(clean) - 1);
      }
      if (slen > 0) {
        encode(table_->view(), src, slen, scratch_->encoder, &scratch_->z);
        if (scratch_->z.hits == 0) return Status::kInvalidArgument;
        std::copy_n(scratch_->z.z, dim, &Z_batch[i * dim]);
        R_batch[i] = scratch_->z.radius;
        has_ex[i] = 1;
        norm_texts[i].assign(src, slen);
      }
    }
    size_t n_to_add_ex = 0;
    for (uint8_t h : has_ex) n_to_add_ex += h;
    if (head_.last_id() + n_to_add_ex > kMaxExampleId) return Status::kCapacity;
    const uint32_t base_c = head_.classes();
    std::vector<uint8_t> claimed(base_c + n, 0);
    for (size_t i = 0; i < n; ++i) {
      const int32_t other = specs[i].info.converse_of;
      if (other < -1 || other >= int32_t(base_c + i)) return Status::kInvalidArgument;
      if (other >= 0) {
        const size_t uo = size_t(other);
        if (uo < base_c && (!head_.active(uint32_t(uo)) || routes_[uo].converse_of >= 0)) return Status::kInvalidArgument;
        if (uo >= base_c && specs[uo - base_c].info.converse_of >= 0) return Status::kInvalidArgument;
        if (claimed[uo]) return Status::kInvalidArgument;
        claimed[uo] = 1;
      }
    }
    head_.reserve_for_batch(base_c + n, head_.examples() + n_to_add_ex);
    routes_.reserve(routes_.size() + n);
    std::vector<uint32_t> cids(n);
    const bool bulk_compact = n_to_add_ex > 0;
    for (size_t i = 0; i < n; ++i) {
      const Status st = bulk_compact ? head_.add_class_for_compact(&cids[i]) : head_.add_class(&cids[i]);
      if (st != Status::kOk) return st;
      routes_.push_back(specs[i].info);
      const int32_t other = specs[i].info.converse_of;
      if (other >= 0) routes_[size_t(other)].converse_of = int32_t(cids[i]);
      if (out_tools) out_tools[i] = cids[i];
    }
    for (size_t i = 0; i < n; ++i) {
      uint64_t eid = 0;
      if (has_ex[i]) {
        const Status st = head_.append_for_compact(&Z_batch[i * dim], R_batch[i], cids[i], &eid);
        if (st != Status::kOk) return st;
        shadow_mgr_.add_support(eid, cids[i], norm_texts[i].data(), norm_texts[i].size());
      }
      if (out_example_ids) out_example_ids[i] = eid;
    }
    if (bulk_compact) {
      head_.prepare_priors_for_compact();
      head_.compact(compact_tol);
    }
    publish();
    return Status::kOk;
  }

  /// Removes a tool and its examples. Its number stays reserved, so the numbers of the other tools do not move.
  Status remove_route(uint32_t tool) {
    const Status st = head_.remove_class(tool);
    if (st != Status::kOk) return st;
    shadow_mgr_.remove_class_supports(tool);
    if (routes_[tool].converse_of >= 0) routes_[size_t(routes_[tool].converse_of)].converse_of = -1;
    routes_[tool] = RouteInfo();
    publish();
    return st;
  }
  /// Learns one labelled text (sub-millisecond at 150..1,000 tools). `id` is what unlearn() needs.
  Status learn(const char* text, size_t len, uint32_t tool, uint64_t* id) { return add(text, len, tool, id, true); }
  /// Stores a text without updating the weights: for bulk loading, followed by compact().
  Status append(const char* text, size_t len, uint32_t tool, uint64_t* id) { return add(text, len, tool, id, false); }
  /// Deletes the stored vector at once and moves the weights close to where they would be without it.
  Status unlearn(uint64_t id) {
    const Status st = head_.unlearn(id);
    if (st == Status::kOk) {
      shadow_mgr_.remove_support(id);
      publish();
    }
    return st;
  }
  LiveHead::CompactReport compact(float rel_tol = 1e-3f) {
    const auto r = head_.compact(rel_tol);
    publish();
    return r;
  }
  /// Background compaction: work on copy_head() in another thread, then hand the result back here.
  LiveHead copy_head() const { return head_; }
  void adopt_head(LiveHead compacted) {
    compacted.catch_up(head_);
    head_ = std::move(compacted);
    publish();
  }
  /// Enables zero-label Lexical Shadow Residualization (sparse Okapi BM25 / rare-IDF minus Nadaraya-Watson anchor shadow).
  /// When `anchors` is empty, automatically uses the registered tool descriptions & support texts as the anchor bank.
  void enable_lexical_shadow(const std::vector<std::string>& anchors = {},
                             const LexicalShadowOptions& opt = LexicalShadowOptions()) {
    shadow_mgr_.configure_lexical(anchors, opt);
    publish();
  }
  void disable_lexical_shadow() {
    shadow_mgr_.disable_lexical();
    publish();
  }

  /// Enables zero-label cross-space Shadow Residualization between this router's primary `.spnx` table and `sec_table`.
  Status enable_table_shadow(std::shared_ptr<const Table> sec_table,
                             const std::vector<std::string>& anchors = {},
                             const TableShadowOptions& opt = TableShadowOptions()) {
    if (!sec_table) return Status::kInvalidArgument;
    const TableView sv = sec_table->view();
    const Status st = shadow_mgr_.configure_table(std::move(sec_table), sv, anchors, opt);
    if (st == Status::kOk) publish();
    return st;
  }
  void disable_table_shadow() {
    shadow_mgr_.disable_table();
    publish();
  }
  bool shadow_active() const noexcept { return shadow_mgr_.active(); }

  /// Selects the out-of-scope rejection rule (kEnergy, kPrototype, or kBonferroniDual). Re-calibrate after switching.
  Status set_scope_gate(ScopeGate mode) {
    if (uint32_t(mode) > uint32_t(ScopeGate::kBonferroniDual)) return Status::kInvalidArgument;
    opt_.scope_gate = mode;
    policy_.gate_mode = uint32_t(mode);
    policy_.calibrated = 0;
    publish();
    return Status::kOk;
  }
  /// Recomputes the scope gate and the shortlist sets without held-out data. Call it after bulk changes.
  void calibrate() {
    spinarc::calibrate(head_, opt_.calibration, &policy_);
    publish();
  }
  struct HeldoutTextQuery {
    const char* text = nullptr;
    size_t len = 0;
    const uint32_t* gold = nullptr;
    uint32_t n_gold = 0;
  };
  /// Exact split-conformal calibration of scope and multi-tool shortlist thresholds on held-out in-scope user queries.
  Status calibrate_heldout(const HeldoutTextQuery* queries, size_t n_queries, double eps_set = 0.05, double eps_scope = 0.01) {
    if (n_queries == 0 || !queries) return Status::kInvalidArgument;
    if (!shadow_mgr_.active()) {
      std::vector<float> Z(n_queries * table_->view().dim, 0.f);
      std::vector<HeldoutQuery> hq(n_queries);
      for (size_t i = 0; i < n_queries; ++i) {
        if (queries[i].len > 0 && !queries[i].text) return Status::kInvalidArgument;
        encode(table_->view(), queries[i].text ? queries[i].text : "", queries[i].len, scratch_->encoder, &scratch_->z);
        std::copy_n(scratch_->z.z, table_->view().dim, &Z[i * table_->view().dim]);
        hq[i] = {&Z[i * table_->view().dim], scratch_->z.radius, scratch_->z.hits, queries[i].gold, queries[i].n_gold};
      }
      const Status st = spinarc::calibrate_heldout(head_, hq.data(), n_queries, eps_set, eps_scope, &policy_);
      if (st == Status::kOk) publish();
      return st;
    }
    if (!(eps_set >= 0.0 && eps_set < 1.0) || !(eps_scope >= 0.0 && eps_scope < 1.0)) return Status::kInvalidArgument;
    HeadSnapshot snap;
    head_.snapshot(snap);
    const size_t k = snap.routable.size();
    if (k == 0) return Status::kInvalidArgument;
    const auto sh_snap = shadow_mgr_.build_snapshot(table_->view(), snap.routable);
    std::vector<float> scope_scores, proto_scores, misses;
    scope_scores.reserve(n_queries);
    proto_scores.reserve(n_queries);
    misses.reserve(n_queries);
    const bool need_proto = scope_mode_uses_proto(policy_.gate_mode);
    for (size_t i = 0; i < n_queries; ++i) {
      if (queries[i].n_gold == 0 || !queries[i].gold || (queries[i].len > 0 && !queries[i].text))
        return Status::kInvalidArgument;
      const char* qt = queries[i].text ? queries[i].text : "";
      encode(table_->view(), qt, queries[i].len, scratch_->encoder, &scratch_->z);
      if (scratch_->z.hits == 0) {
        scope_scores.push_back(-1.f);
        proto_scores.push_back(-2.f);
        misses.push_back(1.f);
        continue;
      }
      float pcos = -2.f;
      snap.logits(scratch_->z.z, scratch_->logits, need_proto ? &pcos : nullptr);
      if (sh_snap) sh_snap->apply(qt, queries[i].len, scratch_->z.z, k, scratch_->ensure_shadow(), scratch_->logits, need_proto ? &pcos : nullptr);
      const Scores sc = score(scratch_->logits, k, scratch_->z.radius, scratch_->probs);
      scope_scores.push_back(sc.energy);
      proto_scores.push_back(pcos);
      float worst_miss = 0.f;
      for (uint32_t g = 0; g < queries[i].n_gold; ++g) {
        const uint32_t c = queries[i].gold[g];
        const auto it = std::lower_bound(snap.routable.begin(), snap.routable.end(), c);
        const float miss = (it != snap.routable.end() && *it == c) ? (1.f - scratch_->probs[size_t(it - snap.routable.begin())]) : 1.f;
        if (miss > worst_miss) worst_miss = miss;
      }
      misses.push_back(worst_miss);
    }
    const float q_set = conformal_quantile(std::move(misses), eps_set);
    const float q_clamped = std::isinf(q_set) ? 1.f : std::min(std::max(q_set, 0.f), 1.f);
    for (uint32_t b = 0; b < kShotBuckets; ++b) policy_.set_quantile[b] = q_clamped;
    const double eff_eps = policy_.gate_mode == uint32_t(ScopeGate::kBonferroniDual) ? 0.5 * eps_scope : eps_scope;
    const size_t m = size_t(std::floor(double(n_queries + 1) * eff_eps + 1e-12));
    float emin = 0.f, pmin = -2.f;
    uint32_t weak = 1;
    if (policy_.gate_mode != uint32_t(ScopeGate::kPrototype)) {
      if (m >= 1 && m <= scope_scores.size()) {
        const auto at = scope_scores.begin() + std::ptrdiff_t(m - 1);
        std::nth_element(scope_scores.begin(), at, scope_scores.end());
        if (*at >= 0.f) { emin = *at; weak = 0; }
      }
    }
    if (need_proto) {
      if (m >= 1 && m <= proto_scores.size()) {
        const auto at = proto_scores.begin() + std::ptrdiff_t(m - 1);
        std::nth_element(proto_scores.begin(), at, proto_scores.end());
        if (*at > -1.5f) { pmin = *at; if (policy_.gate_mode == uint32_t(ScopeGate::kPrototype)) weak = 0; }
        else { weak = 1; }
      } else {
        weak = 1;
      }
    }
    policy_.energy_min = emin;
    policy_.proto_min = pmin;
    policy_.weak_energy = weak;
    policy_.calibrated = 1;
    publish();
    return Status::kOk;
  }
  /// Exact split-conformal calibration for `route_clauses()` using clause-max probability nonconformity V_i = max_{g in Y*} (1 - P_g^max(x_i))
  /// and clause-max energy E_i^max = max_s E(s). Guarantees finite-sample P(not ABSTAIN and Y* subseteq C_clause(X)) >= 1 - eps_scope - eps_set.
  Status calibrate_clauses_heldout(const HeldoutTextQuery* queries, size_t n_queries, double eps_set = 0.05, double eps_scope = 0.01) {
    if (n_queries == 0 || !queries || !(eps_set >= 0.0 && eps_set < 1.0) || !(eps_scope >= 0.0 && eps_scope < 1.0))
      return Status::kInvalidArgument;
    HeadSnapshot snap;
    head_.snapshot(snap);
    const size_t k = snap.routable.size();
    if (k == 0) return Status::kInvalidArgument;
    const auto sh_snap = shadow_mgr_.build_snapshot(table_->view(), snap.routable);
    std::vector<float> scope_scores, proto_scores, misses;
    scope_scores.reserve(n_queries);
    proto_scores.reserve(n_queries);
    misses.reserve(n_queries);
    const bool need_proto = scope_mode_uses_proto(policy_.gate_mode);
    for (size_t i = 0; i < n_queries; ++i) {
      if (queries[i].n_gold == 0 || !queries[i].gold || (queries[i].len > 0 && !queries[i].text))
        return Status::kInvalidArgument;
      const char* qt = queries[i].text ? queries[i].text : "";
      TextSpan spans[kMaxClauses];
      const uint32_t ns = split_clauses(qt, queries[i].len, spans);
      std::fill_n(scratch_->pmax, k, 0.f);
      float emax = -1.f, pmax_cos = -2.f;
      uint32_t any_hits = 0;
      for (uint32_t r = 0; r < ns; ++r) {
        encode(table_->view(), qt + spans[r].off, spans[r].len, scratch_->encoder, &scratch_->z);
        if (scratch_->z.hits == 0) continue;
        ++any_hits;
        float pcos = -2.f;
        snap.logits(scratch_->z.z, scratch_->logits, need_proto ? &pcos : nullptr);
        if (sh_snap) sh_snap->apply(qt + spans[r].off, spans[r].len, scratch_->z.z, k, scratch_->ensure_shadow(), scratch_->logits, need_proto ? &pcos : nullptr);
        const Scores sc = score(scratch_->logits, k, scratch_->z.radius, scratch_->probs);
        if (sc.energy > emax) emax = sc.energy;
        if (pcos > pmax_cos) pmax_cos = pcos;
        for (size_t j = 0; j < k; ++j)
          if (scratch_->probs[j] > scratch_->pmax[j]) scratch_->pmax[j] = scratch_->probs[j];
      }
      if (any_hits == 0) {
        scope_scores.push_back(-1.f);
        proto_scores.push_back(-2.f);
        misses.push_back(1.f);
        continue;
      }
      scope_scores.push_back(emax);
      proto_scores.push_back(pmax_cos);
      float worst_miss = 0.f;
      for (uint32_t g = 0; g < queries[i].n_gold; ++g) {
        const uint32_t c = queries[i].gold[g];
        const auto it = std::lower_bound(snap.routable.begin(), snap.routable.end(), c);
        const float miss = (it != snap.routable.end() && *it == c) ? (1.f - scratch_->pmax[size_t(it - snap.routable.begin())]) : 1.f;
        if (miss > worst_miss) worst_miss = miss;
      }
      misses.push_back(worst_miss);
    }
    const float q_set = conformal_quantile(std::move(misses), eps_set);
    const float q_clamped = std::isinf(q_set) ? 1.f : std::min(std::max(q_set, 0.f), 1.f);
    for (uint32_t b = 0; b < kShotBuckets; ++b) policy_.set_quantile[b] = q_clamped;
    const double eff_eps = policy_.gate_mode == uint32_t(ScopeGate::kBonferroniDual) ? 0.5 * eps_scope : eps_scope;
    const size_t m = size_t(std::floor(double(n_queries + 1) * eff_eps + 1e-12));
    float emin = 0.f, pmin = -2.f;
    uint32_t weak = 1;
    if (policy_.gate_mode != uint32_t(ScopeGate::kPrototype)) {
      if (m >= 1 && m <= scope_scores.size()) {
        const auto at = scope_scores.begin() + std::ptrdiff_t(m - 1);
        std::nth_element(scope_scores.begin(), at, scope_scores.end());
        if (*at >= 0.f) { emin = *at; weak = 0; }
      }
    }
    if (need_proto) {
      if (m >= 1 && m <= proto_scores.size()) {
        const auto at = proto_scores.begin() + std::ptrdiff_t(m - 1);
        std::nth_element(proto_scores.begin(), at, proto_scores.end());
        if (*at > -1.5f) { pmin = *at; if (policy_.gate_mode == uint32_t(ScopeGate::kPrototype)) weak = 0; }
        else { weak = 1; }
      } else {
        weak = 1;
      }
    }
    policy_.energy_min = emin;
    policy_.proto_min = pmin;
    policy_.weak_energy = weak;
    policy_.calibrated = 1;
    publish();
    return Status::kOk;
  }
  /// Reports whether tools[0] was right. Decisions that may not be used are ignored: labels that exist only because the
  /// router was unsure would make the threshold too permissive.
  bool record_outcome(const Decision& d, bool correct) {
    if (!d.calibration || !risk_.record(d.confidence, correct)) return false;
    policy_.direct_above = risk_.threshold();
    publish();
    return true;
  }
  const Policy& policy() const { return policy_; }
  const LiveHead& head() const { return head_; }

  // ---- persistence ----

  /// Examples, weights, tool list, scope gate and shortlist sets. Bound to the digest of the table.
  std::vector<uint8_t> save() const {
    std::vector<float> z, radius, w(size_t(head_.classes()) * (head_.dim() + 1));
    std::vector<uint64_t> id;
    std::vector<uint32_t> cls;
    head_.for_each_example([&](uint64_t i, uint32_t c, const float* x, float r) {
      id.push_back(i); cls.push_back(c); radius.push_back(r); z.insert(z.end(), x, x + head_.dim());
    });
    std::vector<StoredRoute> routes;
    for (uint32_t c = 0; c < head_.classes(); ++c) {
      head_.stored_weights(c, &w[size_t(c) * (head_.dim() + 1)]);
      routes.push_back({routes_[c].flags, routes_[c].converse_of, head_.active(c), 0});
    }
    const StoredState state = {head_.last_id(), head_.updates_since_compact(), 0};
    FileHeader h = *table_->base().header;
    h.kind = kKindHead;
    h.base_digest = table_->digest();
    h.n_rows = uint32_t(id.size());
    detail::ImageWriter out;
    out.add(kSecExampleZ, 4, z.data(), z.size() * 4);
    out.add(kSecExampleId, 8, id.data(), id.size() * 8);
    out.add(kSecExampleClass, 4, cls.data(), cls.size() * 4);
    out.add(kSecExampleRadius, 4, radius.data(), radius.size() * 4);
    out.add(kSecWeights, 4, w.data(), w.size() * 4);
    out.add(kSecRoutes, sizeof(StoredRoute), routes.data(), routes.size() * sizeof(StoredRoute));
    out.add(kSecPolicy, sizeof(Policy), &policy_, sizeof(Policy));
    out.add(kSecState, sizeof(StoredState), &state, sizeof(StoredState));
    return out.finish(h);
  }
  /// Restores a saved head into this empty router; on failure the router stays empty. Decisions are the saved router's, bit
  /// for bit. Outcomes are not stored, so direct runs need a new warm-up, and the settings in Options stay those of this
  /// router: a file cannot lower the audit rate. Nothing in the file is trusted.
  Status load(const Blob& file) {
    if (head_.classes() != 0) return Status::kInvalidArgument;
    const FileHeader* h = nullptr;
    Status st = detail::parse_header(file.data(), file.size(), kKindHead, &h);
    if (st != Status::kOk) return st;
    if (h->base_digest != table_->digest() || h->dim != head_.dim()) return Status::kDigestMismatch;
    if (!verify_digest(h)) return Status::kCorrupt;
    const uint64_t n = h->n_rows, k = detail::section_bytes(h, kSecRoutes) / sizeof(StoredRoute), dim = h->dim;
    if (k > kMaxClasses) return Status::kCorrupt;
    const void *z, *id, *cls, *rad, *w, *rt, *pol, *sta;
    if ((st = detail::need_section(h, kSecExampleZ, 4, n * dim, &z)) != Status::kOk || (st = detail::need_section(h, kSecExampleId, 8, n, &id)) != Status::kOk ||
        (st = detail::need_section(h, kSecExampleClass, 4, n, &cls)) != Status::kOk || (st = detail::need_section(h, kSecExampleRadius, 4, n, &rad)) != Status::kOk ||
        (st = detail::need_section(h, kSecWeights, 4, k * (dim + 1), &w)) != Status::kOk || (st = detail::need_section(h, kSecRoutes, sizeof(StoredRoute), k, &rt)) != Status::kOk ||
        (st = detail::need_section(h, kSecPolicy, sizeof(Policy), 1, &pol)) != Status::kOk || (st = detail::need_section(h, kSecState, sizeof(StoredState), 1, &sta)) != Status::kOk)
      return st;
    Policy policy;
    std::memcpy(&policy, pol, sizeof policy);
    if (!detail::all_within(&policy.energy_min, 1, 1e30f) || policy.energy_min < 0.f ||
        !detail::all_within(&policy.proto_min, 1, 2.5f) ||
        policy.calibrated > 1 || policy.weak_energy > 1 || policy.gate_mode > uint32_t(ScopeGate::kBonferroniDual))
      return Status::kCorrupt;
    for (float q : policy.set_quantile)
      if (!(q >= 0.f && q <= 1.f)) return Status::kCorrupt;
    LiveHead head(h->dim, opt_.head);
    std::vector<RouteInfo> routes;
    const auto* r = static_cast<const StoredRoute*>(rt);
    for (uint32_t c = 0; c < k; ++c) {
      const int64_t other = r[c].converse_of;
      if (r[c].active > 1 || other < -1 || other >= int64_t(k) || other == int64_t(c)) return Status::kCorrupt;
      if (other >= 0 && (!r[c].active || !r[other].active || r[other].converse_of != int32_t(c))) return Status::kCorrupt;
      uint32_t got;
      if (head.add_class(&got) != Status::kOk) return Status::kCapacity;
      routes.push_back({r[c].flags, r[c].converse_of});
    }
    for (uint32_t c = 0; c < k; ++c)
      if (!r[c].active) head.remove_class(c);
    for (uint32_t c = 0; c < k; ++c)
      if (r[c].active && head.set_weights(c, static_cast<const float*>(w) + c * (dim + 1)) != Status::kOk) return Status::kCorrupt;
    for (uint64_t i = 0; i < n; ++i)
      if (head.restore(static_cast<const float*>(z) + i * dim, static_cast<const float*>(rad)[i], static_cast<const uint32_t*>(cls)[i], static_cast<const uint64_t*>(id)[i]) != Status::kOk)
        return Status::kCorrupt;
    const auto* state = static_cast<const StoredState*>(sta);
    if (head.resume(state->last_id, state->updates) != Status::kOk) return Status::kCorrupt;
    policy.direct_above = std::numeric_limits<float>::infinity();
    policy.audit_rate = policy_.audit_rate;
    policy.min_direct_shots = policy_.min_direct_shots;
    head_ = std::move(head);
    routes_ = std::move(routes);
    policy_ = policy;
    shadow_mgr_.clear_all();
    shadow_mgr_.reset_supports();
    publish();
    return Status::kOk;
  }

 private:
  struct Published {
    uint64_t epoch = 0;
    HeadSnapshot head;
    Policy policy;
    std::vector<RouteInfo> routes;
    std::vector<float> max_miss;  // per routable tool: listed if (1.f - prob) <= max_miss (exact nonconformity match)
    std::shared_ptr<const ShadowPublished> shadow;  // nullptr when Shadow Residual is disabled
  };

  static void add_tool(const HeadSnapshot& h, const float* probs, uint32_t tool, Decision* d) noexcept {
    const auto it = std::lower_bound(h.routable.begin(), h.routable.end(), tool);
    if (it == h.routable.end() || *it != tool) return;
    for (uint32_t i = 0; i < d->n_tools; ++i)
      if (d->tools[i] == tool) return;
    const uint32_t at = std::min(d->n_tools, kMaxShortlist - 1);
    d->tools[at] = uint16_t(tool);
    d->probs[at] = probs[it - h.routable.begin()];
    d->n_tools = at + 1;
  }
  /// The best tool plus every tool c with 1 - p_c <= quantile(shots of c), best first.
  static void list_tools(const Published& s, const float* probs, uint32_t best, Decision* d) noexcept {
    const HeadSnapshot& h = s.head;
    uint32_t n = 0;
    const auto offer = [&](uint32_t i) {
      if (n == kMaxShortlist) {
        d->flags |= kFlagListCut;
        if (probs[i] <= d->probs[n - 1]) return;
        --n;
      }
      uint32_t at = n++;
      for (; at > 1 && d->probs[at - 1] < probs[i]; --at) { d->probs[at] = d->probs[at - 1]; d->tools[at] = d->tools[at - 1]; }
      d->probs[at] = probs[i];
      d->tools[at] = uint16_t(h.routable[i]);
    };
    offer(best);
    for (uint32_t i = 0; i < h.routable.size(); ++i)
      if ((1.f - probs[i]) <= s.max_miss[i] && i != best) offer(i);
    d->n_tools = n;
  }
  /// "don't X, Y": if both halves are in scope and name different tools, list exactly these two and return true.
  bool split_negated(const Published& snap, const char* text, size_t len, const Negation& neg, RouteScratch& s, Decision* d) const noexcept {
    const HeadSnapshot& h = snap.head;
    uint32_t pick[2];
    float prob[2];
    for (int side = 0; side < 2; ++side) {
      const char* t = side ? text + neg.b_begin : text;
      encode(table_->view(), t, side ? len - neg.b_begin : neg.a_end, s.encoder, &s.part);
      if (s.part.hits == 0) return false;
      const size_t slen = side ? len - neg.b_begin : neg.a_end;
      float pcos = -2.f;
      h.logits(s.part.z, s.logits, scope_needs_proto(snap.policy) ? &pcos : nullptr);
      if (snap.shadow) {
        if (ShadowScratch* ss = (s.shadow ? s.shadow.get() : (s.shadow.reset(new (std::nothrow) ShadowScratch), s.shadow.get())))
          snap.shadow->apply(t, slen, s.part.z, h.routable.size(), *ss, s.logits, scope_needs_proto(snap.policy) ? &pcos : nullptr);
      }
      const Scores sc = score(s.logits, h.routable.size(), s.part.radius, s.probs);
      if (scope_rejects(snap.policy, h.routable.size(), sc.energy, pcos)) return false;
      pick[side] = h.routable[sc.best];
      prob[side] = sc.p1;
    }
    if (pick[0] == pick[1]) return false;
    const int first = prob[1] >= prob[0] ? 1 : 0;
    d->n_tools = 2;
    d->tools[0] = uint16_t(pick[first]);
    d->probs[0] = prob[first];
    d->tools[1] = uint16_t(pick[1 - first]);
    d->probs[1] = prob[1 - first];
    d->flags = (d->flags & ~(kFlagListCut | kFlagYoungTool | kFlagArgsUnresolved)) | kFlagNegation;
    for (uint32_t i = 2; i < kMaxShortlist; ++i) { d->tools[i] = 0; d->probs[i] = 0.f; }
    return true;
  }

  Status add(const char* text, size_t len, uint32_t tool, uint64_t* id, bool update) {
    encode(table_->view(), text, len, scratch_->encoder, &scratch_->z);
    if (scratch_->z.hits == 0) return Status::kInvalidArgument;
    const Encoding& z = scratch_->z;
    uint64_t local_id = 0;
    uint64_t* out_id = id ? id : &local_id;
    const Status st = update ? head_.learn(z.z, z.radius, tool, out_id) : head_.append(z.z, z.radius, tool, out_id);
    if (st == Status::kOk) {
      shadow_mgr_.add_support(*out_id, tool, text, len);
      if (update) publish();
    }
    return st;
  }
  void publish() {
    cell_.publish([&](Published& p) {
      head_.snapshot(p.head);
      p.policy = policy_;
      p.routes.assign(routes_.begin(), routes_.end());
      p.max_miss.clear();
      for (uint32_t c : p.head.routable) p.max_miss.push_back(policy_.set_quantile[shot_bucket(p.head.shots[c])]);
      p.shadow = shadow_mgr_.build_snapshot(table_->view(), p.head.routable);
    });
  }

  std::shared_ptr<const Table> table_;
  Options opt_;
  LiveHead head_;
  std::vector<RouteInfo> routes_;
  Policy policy_;
  RiskController risk_;
  ShadowManager shadow_mgr_;
  std::unique_ptr<RouteScratch> scratch_;
  mutable SnapshotCell<Published> cell_;
};

/// Gateway helper: writes the JSON array of the selected tools. `tool_json[i]` is the caller's serialised definition of
/// tool i (for example an entry of an OpenAI-style `tools` list); it is copied verbatim. For ABSTAIN the array is empty.
inline size_t write_tools_json(const Decision& d, const char* const* tool_json, size_t n_json, char* out, size_t cap) noexcept {
  if (!out) cap = 0;
  if (cap) out[0] = 0;
  if (d.n_tools > kMaxShortlist || (d.n_tools && !tool_json)) return 0;
  for (uint32_t i = 0; i < d.n_tools; ++i)
    if (d.tools[i] >= n_json || !tool_json[d.tools[i]]) return 0;
  size_t n = 0;
  const auto put = [&](const char* s, size_t len) {
    if (n + len < cap) std::memcpy(out + n, s, len);
    n += len;
  };
  put("[", 1);
  for (uint32_t i = 0; i < d.n_tools; ++i) {
    if (i) put(",", 1);
    put(tool_json[d.tools[i]], std::strlen(tool_json[d.tools[i]]));
  }
  put("]", 1);
  if (cap) out[n < cap ? n : cap - 1] = 0;
  return n;
}

}  // namespace spinarc
