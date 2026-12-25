// Spinarc v1.0 gate: from logits to one of three actions, with thresholds that come from data instead of constants.
//
//   DIRECT     run the tool without asking a model. Bounded by conformal risk control on P(DIRECT and wrong).
//   SHORTLIST  hand a few candidate tools to a model.
//   ABSTAIN    no tool of this catalogue fits.
//
// What each part promises:
//   RiskController   E[DIRECT and wrong] <= alpha for exchangeable traffic. It only learns from outcomes that were
//                    labelled no matter what the router decided, so a share of the traffic is audited for ever.
//   shortlist sets   shot-bucketed conformal coverage about 1 - eps, from donor truncation and leave-one-out scores. A catalogue
//                    in which no tool has a second example uses a fixed threshold; see calibrate().
//   scope gate       per-query excess centered energy over that query's flat-logit Jensen floor (r * T * log K_routable)
//                    plus a low radial OOV floor, preventing short valid queries from failing the Jensen offset and
//                    preventing long flat-logit OOS queries from clearing the gate on length alone.
#pragma once
#include "live_head.hpp"

namespace spinarc {

constexpr float kTemperature = 0.5f;     // softmax and energy temperature
constexpr uint32_t kMaxShortlist = 16;
constexpr uint32_t kShotBuckets = 6;     // 1, 2, 3-4, 5-7, 8-11, 12+
constexpr uint32_t kShotBucketLow[kShotBuckets] = {1, 2, 3, 5, 8, 12};

inline uint32_t shot_bucket(uint32_t shots) noexcept {
  uint32_t b = 0;
  while (b + 1 < kShotBuckets && shots >= kShotBucketLow[b + 1]) ++b;
  return b;
}

// ---- scores --------------------------------------------------------------------------------------------------------

struct Scores {
  uint32_t best = 0;   // position in the logit array
  float p1 = 0.f;
  float energy = 0.f;  // radius * T * log sum exp((l - mean l) / T); at least radius * T * log k, 0 for a single class
};

/// Fills `probs` with softmax(l / T). The energy uses centred logits: adding one vector to every class row changes no
/// probability and must not change the gate either.
inline Scores score(const float* l, size_t k, float radius, float* probs) noexcept {
  Scores s;
  if (k == 0) return s;
  float top[8], sum8[8] = {0.f};  // eight lanes, so that the compiler can vectorise without reordering float sums
  for (float& x : top) x = l[0];
  const size_t whole = k - k % 8;
  for (size_t j = 0; j < whole; j += 8)
    for (size_t q = 0; q < 8; ++q) {
      top[q] = l[j + q] > top[q] ? l[j + q] : top[q];
      sum8[q] += l[j + q];
    }
  float mx = l[0];
  double mean = 0;
  for (size_t q = 0; q < 8; ++q) { mx = std::max(mx, top[q]); mean += double(sum8[q]); }
  for (size_t j = whole; j < k; ++j) { mx = std::max(mx, l[j]); mean += double(l[j]); }
  mean /= double(k);
  while (s.best + 1 < k && l[s.best] != mx) ++s.best;  // bounded even if a logit is NaN
  const double sum = detail::exp_all(l, k, mx, 1.f / kTemperature, probs);
  const float inv = float(1.0 / sum);
  for (size_t i = 0; i < k; ++i) probs[i] *= inv;
  s.p1 = probs[s.best];
  s.energy = radius * float((double(mx) - mean) + double(kTemperature) * std::log(sum));
  return s;
}

// ---- conformal thresholds ------------------------------------------------------------------------------------------

/// Smallest q with coverage >= 1 - eps for one more exchangeable score. +infinity if there are too few scores.
inline float conformal_quantile(std::vector<float> scores, double eps) {
  const double k = std::ceil(double(scores.size() + 1) * (1.0 - eps) - 1e-9);
  if (scores.empty() || k > double(scores.size())) return std::numeric_limits<float>::infinity();
  const auto at = scores.begin() + std::ptrdiff_t(std::max(1.0, k)) - 1;
  std::nth_element(scores.begin(), at, scores.end());
  return *at;
}

/// Smallest t such that running every query with confidence > t keeps E[run and wrong] <= alpha.
/// `errors`: confidences of the wrong answers among `n` labelled queries. +infinity while n < 1 / alpha - 1.
inline float risk_threshold(std::vector<float> errors, size_t n, double alpha) {
  const double m = std::floor(alpha * double(n + 1) - 1.0 + 1e-9);  // wrong runs we can afford
  if (!(m >= 0)) return std::numeric_limits<float>::infinity();  // must be handled before any indexing
  if (m >= double(errors.size())) return 0.f;
  const auto at = errors.begin() + std::ptrdiff_t(m);
  std::nth_element(errors.begin(), at, errors.end(), std::greater<float>());
  return *at;
}

/// Online conformal risk control over the most recent labelled queries.
class RiskController {
 public:
  explicit RiskController(double alpha = 0.02, uint32_t min_outcomes = 100, uint32_t window = 4096)
      : alpha_(alpha), min_outcomes_(min_outcomes), window_(std::max(window, 1u)) {}
  /// `confidence` as reported in the decision (0 if a guard blocked it), before the head learned from this query.
  /// False, and nothing recorded, if it is not in [0, 1].
  bool record(float confidence, bool correct) {
    if (!(confidence >= 0.f && confidence <= 1.f)) return false;
    if (ring_.size() < window_) ring_.push_back({confidence, !correct});
    else { ring_[next_] = {confidence, !correct}; next_ = (next_ + 1) % window_; }
    return true;
  }
  float threshold() const {
    if (ring_.size() < min_outcomes_) return std::numeric_limits<float>::infinity();
    std::vector<float> e;
    for (const auto& o : ring_)
      if (o.second) e.push_back(o.first);
    return risk_threshold(std::move(e), ring_.size(), alpha_);
  }
  size_t outcomes() const { return ring_.size(); }

 private:
  double alpha_;
  uint32_t min_outcomes_, window_, next_ = 0;
  std::vector<std::pair<float, bool>> ring_;
};

// ---- policy --------------------------------------------------------------------------------------------------------

/// Out-of-scope rejection rule:
///   kEnergy         : radius-modulated energy E(x) >= energy_min (best for broad / domain-agnostic base tables)
///   kPrototype      : max spherical prototype cosine S_proto(z) >= proto_min (Menon-invariant; strong on in-domain tables)
///   kBonferroniDual : split-budget Bonferroni intersection E_min(eps/2) ^ S_proto(eps/2) (joint <= eps in-scope bound)
enum class ScopeGate : uint32_t { kEnergy = 0, kPrototype = 1, kBonferroniDual = 2 };

/// Everything the routing path needs besides the head. Plain data; published together with the head.
struct Policy {
  float direct_above = std::numeric_limits<float>::infinity();  // DIRECT needs a confidence strictly above this
  float energy_min = 0.f;                                        // below: out of scope under kEnergy / kBonferroniDual
  float proto_min = -2.f;                                        // below: out of scope under kPrototype / kBonferroniDual
  float set_quantile[kShotBuckets] = {1.f, 1.f, 1.f, 1.f, 1.f, 1.f};  // tool c is listed if 1 - p_c <= quantile
  float audit_rate = 0.05f;                                      // share of traffic that is always escalated and labelled
  uint32_t min_direct_shots = 4;                                 // younger tools are never run directly
  uint32_t calibrated = 0;                                       // 0: scope and set_quantile are placeholders
  uint32_t weak_energy = 0;                                      // 1: 1-shot or unrecognised domain; see calibrate()
  uint32_t gate_mode = uint32_t(ScopeGate::kEnergy);             // ScopeGate mode
};

inline bool scope_mode_uses_proto(uint32_t gate_mode) noexcept {
  return gate_mode == uint32_t(ScopeGate::kPrototype) || gate_mode == uint32_t(ScopeGate::kBonferroniDual);
}
inline bool scope_needs_proto(const Policy& p) noexcept {
  return p.calibrated != 0 && p.weak_energy == 0 && scope_mode_uses_proto(p.gate_mode);
}
inline bool scope_rejects(const Policy& p, size_t k, float energy, float max_proto) noexcept {
  if (k <= 1 || !p.calibrated || p.weak_energy) return false;
  if (p.gate_mode == uint32_t(ScopeGate::kPrototype)) return max_proto < p.proto_min;
  if (p.gate_mode == uint32_t(ScopeGate::kBonferroniDual)) return energy < p.energy_min || max_proto < p.proto_min;
  return energy < p.energy_min;
}
static_assert(std::is_trivially_copyable<Policy>::value, "Policy is stored in head files");

struct CalibrationOptions {
  double eps = 0.05;            // shortlist miss rate
  float energy_share = 0.30f;   // energy_min = floor(q_r) + share * median excess of held-out support examples
  float min_radius = 0.75f;     // median length of the encoded support examples below which the table does not know the domain
  float one_shot_prob = 0.004f; // tools are listed from this probability on while no tool has a second example
  uint32_t samples = 240;       // leave-one-out examples
  uint32_t trials = 24;         // simulated registrations per shot bucket
  uint64_t seed = 1;
};

namespace detail {
/// std::shuffle may give another order on another standard library; the same head must get the same thresholds everywhere.
template <class T>
void shuffle(std::vector<T>& v, std::mt19937_64& rng) {
  for (size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[size_t(rng() % i)]);
}
}  // namespace detail

/// Calibrates the scope gate and the shortlist sets without held-out data, using unlearn():
///  - scope gate: forget one support example, score it, learn it back. The gate sits `energy_share` of the median excess
///    above the energy of a flat answer at a typical radius, r * T * log K.
///  - sets: for every bucket, tools with more examples are cut down to the bucket's size and asked about the examples they
///    lost; a leave-one-out score counts for the bucket of the examples that remain. The threshold on the probability of a
///    listed tool grows with the number of examples; a bucket without scores continues that curve by one example.
///  - a catalogue of 1-shot tools shows nothing about the spread within a tool, and no statistic of its geometry predicts
///    it. It gets `one_shot_prob`, the smallest 95 % threshold seen across three catalogues and two teachers.
inline void calibrate(const LiveHead& head, const CalibrationOptions& opt, Policy* policy) {
  struct Ex { uint64_t id; uint32_t c; float radius; };
  std::vector<Ex> all;
  std::vector<std::vector<uint32_t>> by_class(head.classes());
  std::vector<float> Z;
  const uint32_t dim = head.dim();
  head.for_each_example([&](uint64_t id, uint32_t c, const float* z, float radius) {
    by_class[c].push_back(uint32_t(all.size()));
    all.push_back({id, c, radius});
    Z.insert(Z.end(), z, z + dim);
  });
  policy->calibrated = 0;
  if (all.empty()) return;
  std::mt19937_64 rng(opt.seed);
  std::vector<float> logits(head.classes()), probs(head.classes());
  HeadSnapshot snap;
  const auto floor_of = [](float radius, size_t k) { return radius * kTemperature * float(std::log(double(std::max<size_t>(k, 1)))); };
  const auto quantile_of = [](std::vector<float> v, float q) {
    if (v.empty()) return 0.f;
    const size_t idx = std::min(v.size() - 1, size_t(q * float(v.size())));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(idx), v.end());
    return v[idx];
  };
  const auto median = [&](std::vector<float> v) { return quantile_of(std::move(v), 0.5f); };
  const auto eval = [&](const LiveHead& h, uint32_t e, float* excess, float* pcos = nullptr) {
    h.snapshot(snap);
    *excess = 0.f;
    if (pcos) *pcos = -2.f;
    if (snap.routable.empty()) return 1.f;
    snap.logits(&Z[size_t(e) * dim], logits.data(), pcos);
    const Scores s = score(logits.data(), snap.routable.size(), all[e].radius, probs.data());
    *excess = std::max(0.f, s.energy - floor_of(all[e].radius, snap.routable.size()));
    const auto it = std::lower_bound(snap.routable.begin(), snap.routable.end(), all[e].c);
    return it != snap.routable.end() && *it == all[e].c ? 1.f - probs[size_t(it - snap.routable.begin())] : 1.f;
  };

  std::vector<float> excess, radius, loo_proto;
  std::vector<float> misses[kShotBuckets];        // 1 - p of the true tool
  double shots_seen[kShotBuckets] = {0.0};       // examples the tool had left when it was scored, summed
  const auto note = [&](uint32_t left, float miss) {
    misses[shot_bucket(left)].push_back(miss);
    shots_seen[shot_bucket(left)] += left;
  };
  {
    LiveHead h = head;
    std::vector<uint32_t> pick(all.size());
    std::iota(pick.begin(), pick.end(), 0u);
    detail::shuffle(pick, rng);
    pick.resize(std::min<size_t>(pick.size(), std::max(opt.samples, 1u)));
    for (uint32_t e : pick) {
      float x = 0.f, pc = -2.f;
      const uint32_t c = all[e].c;
      h.unlearn(all[e].id);
      const float miss = eval(h, e, &x, &pc);
      radius.push_back(all[e].radius);
      excess.push_back(x);
      if (pc > -1.5f) loo_proto.push_back(pc);
      if (by_class[c].size() >= 2) note(uint32_t(by_class[c].size() - 1), miss);
      h.learn_as(&Z[size_t(e) * dim], all[e].radius, c, all[e].id, nullptr);
    }
  }
  const size_t one_out = misses[kShotBuckets - 1].size();
  std::vector<float> shots;
  for (const auto& v : by_class)
    if (!v.empty()) shots.push_back(float(v.size()));
  const float med_shots = median(shots);
  const float typical = median(radius);
  // At 1..3 shots on larger catalogues (K > 8, where T * log K is large), LOO excess is small relative to T * log K,
  // so a 50th-percentile radius floor falsely rejects shorter valid queries; use a lower radius quantile (0.205 at
  // 1-shot, rising smoothly to 0.50 = median at 8+ shots). Small catalogues (K <= 8, including K = 2 1-shot where
  // LOO leaves 1 class and zero excess) keep the 0.50 median so energy_min does not collapse to min(radius).
  const float r_q = shots.size() <= 8 ? 0.50f : std::min(0.50f, 0.16f + 0.045f * med_shots);
  const float base_r = quantile_of(radius, r_q);
  const float e_share = policy->gate_mode == uint32_t(ScopeGate::kBonferroniDual) ? 0.5f * opt.energy_share : opt.energy_share;
  policy->energy_min = policy->gate_mode == uint32_t(ScopeGate::kPrototype) ? 0.f : (floor_of(base_r, shots.size()) + e_share * median(excess));
  policy->proto_min = -2.f;
  if (scope_mode_uses_proto(policy->gate_mode) && !loo_proto.empty()) {
    const double p_eps = policy->gate_mode == uint32_t(ScopeGate::kBonferroniDual) ? 0.5 * opt.eps : opt.eps;
    const size_t mp = std::max<size_t>(1, size_t(std::floor(double(loo_proto.size() + 1) * p_eps + 1e-12)));
    if (mp <= loo_proto.size()) {
      auto at = loo_proto.begin() + std::ptrdiff_t(mp - 1);
      std::nth_element(loo_proto.begin(), at, loo_proto.end());
      policy->proto_min = *at;
    }
  }
  policy->weak_energy = med_shots < 2.f || typical < opt.min_radius;

  for (uint32_t b = 0; b < kShotBuckets; ++b) {
    const uint32_t keep = kShotBucketLow[b];
    std::vector<uint32_t> donors;
    for (uint32_t c = 0; c < by_class.size(); ++c)
      if (by_class[c].size() > keep) donors.push_back(c);
    detail::shuffle(donors, rng);
    donors.resize(std::min<size_t>(donors.size(), opt.trials));
    for (uint32_t c : donors) {
      std::vector<uint32_t> ex = by_class[c];
      detail::shuffle(ex, rng);
      LiveHead h = head;
      for (size_t i = keep; i < ex.size(); ++i) h.unlearn(all[ex[i]].id);
      for (size_t i = keep; i < ex.size() && i < keep + 12u; ++i) {
        float x;
        note(keep, eval(h, ex[i], &x));
      }
    }
  }
  // Smallest probability at which a tool is listed. The needed value rises about like a power of the number of examples; the
  // first bucket nobody could be scored in is one example ahead of the last one with scores, so follow 0.7 of that power to it.
  float list_from[kShotBuckets];
  double at_shots = 1.0, power = 0.0;
  for (uint32_t b = 0; b < kShotBuckets; ++b) {
    const double n = double(misses[b].size()), mean_shots = shots_seen[b] / std::max(n, 1.0);
    float q = conformal_quantile(misses[b], opt.eps);
    // The last bucket has no upper end: scores of tools with 100 examples must not speak for those with 12,
    // and pooling cut-down scores must never narrow the pure leave-one-out estimate either.
    if (b + 1 == kShotBuckets) {
      const float loo = conformal_quantile(
          std::vector<float>(misses[b].begin(), misses[b].begin() + std::ptrdiff_t(one_out)), opt.eps);
      if (!std::isinf(loo)) q = std::max(q, loo);
      misses[b].erase(misses[b].begin(), misses[b].begin() + std::ptrdiff_t(one_out));
      const float cut_down = conformal_quantile(misses[b], opt.eps);
      if (!std::isinf(cut_down)) q = std::max(q, cut_down);
    }
    if (!std::isinf(q)) {
      list_from[b] = std::max(1.f - q, 1e-6f);
      if (b > 0) power = std::max(0.0, std::log(double(list_from[b] / list_from[b - 1])) / std::log(mean_shots / at_shots));
      at_shots = mean_shots;
    } else if (b == 0) {
      list_from[b] = opt.one_shot_prob;
    } else {
      list_from[b] = list_from[b - 1] * float(std::pow(std::max(1.0, double(kShotBucketLow[b]) / at_shots), 0.7 * power));
      power = 0.0;
    }
  }
  for (uint32_t b = kShotBuckets - 1; b-- > 0;) list_from[b] = std::min(list_from[b], list_from[b + 1]);  // fewer examples: never stricter
  for (uint32_t b = 0; b < kShotBuckets; ++b) policy->set_quantile[b] = 1.f - std::min(list_from[b], 1.f);
  policy->calibrated = 1;
}

/// Held-out encoded validation query with one or more ground-truth tool IDs for exact split-conformal gateway calibration.
struct HeldoutQuery {
  const float* z = nullptr;   // nullptr or hits == 0 indicates zero lexical evidence
  float radius = 0.f;
  uint32_t hits = 0;
  const uint32_t* gold = nullptr;
  uint32_t n_gold = 0;
};

/// Finite-sample distribution-free split-conformal calibration of both the scope gate and multi-label shortlist set on
/// exchangeable in-scope validation queries (Proposition 4):
///   - Scope gate: S_i = -1 if hits == 0 else energy(x_i) >= 0. Setting energy_min to the m = floor((n + 1) * eps_scope)-th
///     order statistic S_(m) (when m >= 1 and S_(m) > 0, else 0) bounds marginal in-scope false abstention by <= eps_scope.
///   - Multi-tool shortlist set: V_i = 1 if hits == 0 or gold_i not subset of routable, else max_{c in gold_i}(1 - p_c(x_i)).
///     Setting set_quantile to min(1, conformal_quantile(V, eps_set)) guarantees P(Y* subseteq C_unclipped(X)) >= 1 - eps_set,
///     and by union bound P(not ABSTAIN and Y* subseteq C_unclipped(X)) >= 1 - eps_scope - eps_set.
inline Status calibrate_heldout(const LiveHead& head, const HeldoutQuery* queries, size_t n_queries,
                                double eps_set, double eps_scope, Policy* policy) {
  if (!policy || (n_queries > 0 && !queries) || !(eps_set >= 0.0 && eps_set < 1.0) || !(eps_scope >= 0.0 && eps_scope < 1.0))
    return Status::kInvalidArgument;
  HeadSnapshot snap;
  head.snapshot(snap);
  if (snap.routable.empty() || n_queries == 0) return Status::kInvalidArgument;
  std::vector<float> logits(snap.routable.size()), probs(snap.routable.size());
  std::vector<float> scope_scores, proto_scores, misses;
  scope_scores.reserve(n_queries);
  proto_scores.reserve(n_queries);
  misses.reserve(n_queries);
  const bool need_proto = scope_mode_uses_proto(policy->gate_mode);
  for (size_t i = 0; i < n_queries; ++i) {
    const HeldoutQuery& q = queries[i];
    if (q.n_gold == 0 || !q.gold) return Status::kInvalidArgument;
    if (!q.z || q.hits == 0) {
      scope_scores.push_back(-1.f);
      proto_scores.push_back(-2.f);
      misses.push_back(1.f);
      continue;
    }
    float pcos = -2.f;
    snap.logits(q.z, logits.data(), need_proto ? &pcos : nullptr);
    const Scores sc = score(logits.data(), snap.routable.size(), q.radius, probs.data());
    scope_scores.push_back(sc.energy);
    proto_scores.push_back(pcos);
    float worst_miss = 0.f;
    for (uint32_t g = 0; g < q.n_gold; ++g) {
      const uint32_t c = q.gold[g];
      const auto it = std::lower_bound(snap.routable.begin(), snap.routable.end(), c);
      const float miss = (it != snap.routable.end() && *it == c) ? (1.f - probs[size_t(it - snap.routable.begin())]) : 1.f;
      if (miss > worst_miss) worst_miss = miss;
    }
    misses.push_back(worst_miss);
  }
  const float q_set = conformal_quantile(std::move(misses), eps_set);
  const float q_clamped = std::isinf(q_set) ? 1.f : std::min(std::max(q_set, 0.f), 1.f);
  for (uint32_t b = 0; b < kShotBuckets; ++b) policy->set_quantile[b] = q_clamped;

  const double eff_eps = policy->gate_mode == uint32_t(ScopeGate::kBonferroniDual) ? 0.5 * eps_scope : eps_scope;
  const size_t m = size_t(std::floor(double(n_queries + 1) * eff_eps + 1e-12));
  float emin = 0.f, pmin = -2.f;
  uint32_t weak = 1;
  if (policy->gate_mode != uint32_t(ScopeGate::kPrototype)) {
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
      if (*at > -1.5f) { pmin = *at; if (policy->gate_mode == uint32_t(ScopeGate::kPrototype)) weak = 0; }
      else { weak = 1; }
    } else {
      weak = 1;
    }
  }
  policy->energy_min = emin;
  policy->proto_min = pmin;
  policy->weak_energy = weak;
  policy->calibrated = 1;
  return Status::kOk;
}

// ---- deterministic zero-heap multi-clause splitter (EN + CJK) -----------------------------------------------------

constexpr uint32_t kMaxClauses = 8;
struct TextSpan { size_t off = 0, len = 0; };

/// Splits `text[0..len)` into Span 0 = full text plus up to `kMaxClauses - 1` sub-clauses (>= 6 bytes after trimming)
/// cut on ASCII/CJK sentence terminators (`.`, `!`, `?`, `;`, `\n`, `。`, `！`, `？`, `；`) and multi-action conjunctions
/// (`" and then "`, `" then "`, `" also "`, `", and "`). Zero heap allocation.
inline uint32_t split_clauses(const char* text, size_t len, TextSpan out[kMaxClauses]) noexcept {
  if (!text || len == 0) return 0;
  out[0] = {0, len};
  uint32_t n = 1;
  const auto trim_push = [&](size_t a, size_t b) {
    while (a < b && uint8_t(text[a]) <= ' ') ++a;
    while (b > a && uint8_t(text[b - 1]) <= ' ') --b;
    if (b - a < 6 || (a == 0 && b == len) || n >= kMaxClauses) return;
    for (uint32_t j = 0; j < n; ++j)
      if (out[j].off == a && out[j].len == b - a) return;
    out[n++] = {a, b - a};
  };
  const auto ci_eq = [&](size_t at, const char* pat, size_t plen) {
    if (at + plen > len) return false;
    for (size_t k = 0; k < plen; ++k) {
      char c = text[at + k];
      if (c >= 'A' && c <= 'Z') c = char(c + 32);
      if (c != pat[k]) return false;
    }
    return true;
  };
  size_t seg_start = 0;
  bool any_cut = false;
  for (size_t i = 0; i < len && n < kMaxClauses;) {
    const uint8_t b0 = uint8_t(text[i]);
    size_t cut_len = 0;
    if (b0 == '.' || b0 == '!' || b0 == '?' || b0 == ';' || b0 == '\n') {
      cut_len = 1;
    } else if (i + 3 <= len && b0 == 0xE3 && uint8_t(text[i + 1]) == 0x80 && uint8_t(text[i + 2]) == 0x82) {
      cut_len = 3;  // 。
    } else if (i + 3 <= len && b0 == 0xEF && uint8_t(text[i + 1]) == 0xBC &&
               (uint8_t(text[i + 2]) == 0x81 || uint8_t(text[i + 2]) == 0x9F || uint8_t(text[i + 2]) == 0x9B)) {
      cut_len = 3;  // ！ ？ ；
    } else if (ci_eq(i, " and then ", 10)) {
      cut_len = 10;
    } else if (ci_eq(i, ", and ", 6)) {
      cut_len = 6;
    } else if (ci_eq(i, " then ", 6)) {
      cut_len = 6;
    } else if (ci_eq(i, " also ", 6)) {
      cut_len = 6;
    } else {
      static constexpr const char* kCjkClauseCuts[] = {
        "、それから", "それから", "、そして", "、ついでに", "、あと",
        "，然后", "然后", "，顺便", "顺便", "，并且", "，接着", "，再",
      };
      for (const char* pat : kCjkClauseCuts) {
        const size_t plen = std::strlen(pat);
        if (i + plen <= len && std::memcmp(text + i, pat, plen) == 0) {
          cut_len = plen;
          break;
        }
      }
    }
    if (cut_len > 0) {
      any_cut = true;
      trim_push(seg_start, i);
      i += cut_len;
      seg_start = i;
    } else {
      ++i;
    }
  }
  if (any_cut && seg_start < len) trim_push(seg_start, len);
  return n;
}

// ---- negation cues -------------------------------------------------------------------------------------------------

/// What a text says about something it does NOT want.
///   kDirective  "don't X[, Y]", "not asking you to X, just Y", Xしないで: never run a tool directly.
///   kContrast   "Y instead of X", "Y rather than X", XではなくY: matters only if the two halves name different tools.
///               Most contrasts live inside one request ("can I use oil instead of vinegar").
/// `cut`: the text can be split into the clauses [0, a_end) and [b_begin, len), and each of them says something. "please",
/// "thanks" or ください alone is no clause: such a rest would be routed to an arbitrary tool.
struct Negation {
  enum Kind : uint8_t { kNone, kContrast, kDirective };
  Kind kind = kNone;
  bool cut = false;
  size_t a_end = 0, b_begin = 0;
};

namespace detail {
struct Cue { const char* text; uint8_t bytes; Negation::Kind kind; };
#define SPN_CUE(s, k) {s, uint8_t(sizeof(s) - 1), Negation::k}
constexpr Cue kCuesJa[] = {SPN_CUE("ではなく", kContrast), SPN_CUE("じゃなくて", kContrast), SPN_CUE("じゃなく", kContrast),
                           SPN_CUE("のはやめて", kDirective), SPN_CUE("しなくていいから", kDirective), SPN_CUE("しないで", kDirective)};
constexpr Cue kCuesZh[] = {SPN_CUE("而不是", kContrast), SPN_CUE("千万不要", kDirective), SPN_CUE("千万别", kDirective),
                           SPN_CUE("请不要", kDirective), SPN_CUE("先不要", kDirective), SPN_CUE("不要", kDirective),
                           SPN_CUE("先别", kDirective)};
#undef SPN_CUE

/// Up to 8 ASCII letters as an integer.
constexpr uint64_t word8(const char* s) noexcept {
  uint64_t v = 0;
  for (uint32_t i = 0; s[i]; ++i) v |= uint64_t(uint8_t(s[i])) << (8 * i);
  return v;
}
/// Words that ask for nothing by themselves.
inline bool filler(uint64_t w) noexcept {
  constexpr uint64_t kWords[] = {word8("please"), word8("pls"), word8("thanks"), word8("thank"), word8("you"), word8("ok"), word8("okay"), word8("no"), word8("nope"), word8("not"), word8("yes"),
                                 word8("yeah"), word8("hey"), word8("hi"), word8("hello"), word8("sorry"), word8("just"), word8("and"), word8("but"), word8("or"), word8("so"), word8("then"), word8("now"),
                                 word8("instead"), word8("of"), word8("it"), word8("that"), word8("this"), word8("to"), word8("for"), word8("me"), word8("do"), word8("yet"), word8("again"), word8("anymore")};
  return std::find(std::begin(kWords), std::end(kWords), w) != std::end(kWords);
}

/// True for code points of which Japanese endings are made: hiragana and the kanji of 下さい, 欲しい, 頂く, 戴く, 貰う, お願い, 致す.
inline bool ending_ja(uint32_t c) noexcept {
  for (uint32_t k : {0x4E0Bu, 0x6B32u, 0x9802u, 0x6234u, 0x8CB0u, 0x9858u, 0x81F4u}) if (c == k) return true;
  return c - 0x3041u < 0x5Fu || c == 0x30FC;
}
/// Start of the first clause at or after `i` that says something; `len` if there is none. Behind しないで often comes only
/// ください, 下さいね。 or お願いします. Marks after such an ending belong to it: "…しないでください。ホテルを予約して".
inline size_t clause_ja(const char* text, size_t len, size_t i) noexcept {
  size_t begin = i;
  while (i < len) {
    const uint32_t c = decode_utf8(reinterpret_cast<const uint8_t*>(text), len, i);
    const Class k = classify(c);
    if (k == kSpace || k == kMark) begin = i;
    else if (!ending_ja(c)) return begin;
  }
  return len;
}
/// Start of the next Chinese clause after a comma/sentence break following a prefix directive ("不要A，先B"), or `i` for infix "B而不是A".
inline size_t clause_zh_after(const char* text, size_t len, size_t i, Negation::Kind kind) noexcept {
  if (kind == Negation::kContrast) {
    while (i < len) {
      size_t next = i;
      const Class k = classify(decode_utf8(reinterpret_cast<const uint8_t*>(text), len, next));
      if (k != kSpace && k != kMark) return i;
      i = next;
    }
    return len;
  }
  // Prefix directive ("不要给老王转账，先查余额"): scan to the clause delimiter after the negated action.
  while (i < len) {
    size_t next = i;
    const uint32_t c = decode_utf8(reinterpret_cast<const uint8_t*>(text), len, next);
    if (c == ',' || c == ';' || c == '.' || c == '!' || c == '?' ||
        c == 0xFF0C || c == 0x3002 || c == 0xFF1B || c == 0xFF01 || c == 0xFF1F || c == 0x3001) {
      i = next;
      while (i < len) {
        size_t n2 = i;
        const Class k2 = classify(decode_utf8(reinterpret_cast<const uint8_t*>(text), len, n2));
        if (k2 != kSpace && k2 != kMark) return i;
        i = n2;
      }
      return len;
    }
    i = next;
  }
  return len;
}
}  // namespace detail

/// Exact string cues for English and Japanese. Other languages: nothing is found and routing is unaffected.
/// A plain negated statement ("my card isn't working", "but don't know how", "and never received it") is not a cue, and
/// neither is "don't forget to X", which asks for X.
inline Negation find_negation(const char* text, size_t len) noexcept {
  Negation r;
  if (len > 2048) return r;  // a document, not an instruction
  uint64_t w = 0, prev = 0;
  uint32_t shift = 0;
  bool clause = true, prev_clause = false, open = false;
  bool armed = false, first = true;
  size_t word_begin = 0, prev_begin = 0;
  bool says = false, says_after = false;
  size_t border = 0, before = 0, after = 0;
  using detail::word8;
  constexpr uint64_t kDont = word8("don't"), kDont2 = word8("dont"), kNever = word8("never"), kDo = word8("do"), kNot = word8("not"), kInstead = word8("instead"), kOf = word8("of"), kRather = word8("rather"), kThan = word8("than");
  constexpr uint64_t kAsking = word8("asking"), kTrying = word8("trying"), kLooking = word8("looking"), kWanting = word8("wanting"), kBut = word8("but"), kExcept = word8("except"), kUnless = word8("unless");
  constexpr uint64_t kAnd = word8("and"), kPlease = word8("please"), kJust = word8("just");
  constexpr uint64_t kNoDirective[] = {word8("know"), word8("have"), word8("want"), word8("need"), word8("think"), word8("see"), word8("like"), word8("care"), word8("remember"), word8("believe"), word8("feel"), word8("get"), word8("understa"), word8("forget"), word8("worry"), word8("mind")};
  const auto split_at = [&](size_t at) {
    if (says) border = at;
    if (r.kind != Negation::kNone && after == 0) after = at;
  };
  const auto found = [&](Negation::Kind kind) {
    if (r.kind == kind) return;
    r.kind = kind;
    before = border;
    after = 0;
    says_after = false;
  };
  const auto end_word = [&] {
    open = false;
    if (armed && std::find(std::begin(kNoDirective), std::end(kNoDirective), w) == std::end(kNoDirective)) found(Negation::kDirective);
    const bool dont = clause && (w == kDont || w == kDont2), do_not = prev == kDo && prev_clause && w == kNot;
    armed = dont || do_not || (first && w == kNever);
    if (prev == kNot && (w == kAsking || w == kTrying || w == kLooking || w == kWanting)) found(Negation::kDirective);
    if (w == kBut || w == kInstead || w == kExcept || w == kUnless) split_at(word_begin);
    else if (prev == kRather && w == kThan) split_at(prev_begin);
    if (r.kind == Negation::kNone && ((prev == kInstead && w == kOf) || (prev == kRather && w == kThan))) found(Negation::kContrast);
    if (!detail::filler(w)) { says = true; says_after |= after != 0; }
    first = false;
    prev_clause = clause;
    prev_begin = word_begin;
    clause = w == kBut || w == kAnd || w == kPlease || w == kJust;
    prev = w;
  };
  for (size_t i = 0; i < len; ++i) {
    uint32_t c = uint8_t(text[i]);
    if (c == 0xE2 && i + 2 < len && uint8_t(text[i + 1]) == 0x80 && uint8_t(text[i + 2]) == 0x99) {
      c = '\'';
      i += 2;
    }
    if ((c | 32u) - 'a' < 26u || (c == '\'' && open)) {
      if (!open) { open = true; word_begin = i; w = 0; shift = 0; }
      if (shift < 64) w |= uint64_t(c == '\'' ? c : c | 32u) << shift;
      shift += 8;
      continue;
    }
    if (open) end_word();
    if (c == ',' || c == ';' || c == '.' || c == '!' || c == '?' || c == ':') {
      clause = true;
      if (i + 1 < len && text[i + 1] == ' ') split_at(i + 1);
    } else if (c == 0xE3 && r.kind == Negation::kNone) {
      for (const detail::Cue& q : detail::kCuesJa)
        if (len - i >= q.bytes && std::memcmp(text + i, q.text, q.bytes) == 0) {
          r.kind = q.kind;
          r.a_end = i;
          r.b_begin = detail::clause_ja(text, len, i + q.bytes);
          r.cut = r.b_begin < len && detail::clause_ja(text, i, 0) < i;
          return r;
        }
      says = true;
      i += 2;
    } else if ((c >= 0xE4 && c <= 0xE9) && r.kind == Negation::kNone) {
      const bool benign_buyao =
          (len - i >= 9 && (std::memcmp(text + i, "不要紧", 9) == 0 || std::memcmp(text + i, "不要忘", 9) == 0)) ||
          (len - i >= 12 && std::memcmp(text + i, "不要担心", 12) == 0);
      if (!benign_buyao) {
        for (const detail::Cue& q : detail::kCuesZh)
          if (len - i >= q.bytes && std::memcmp(text + i, q.text, q.bytes) == 0) {
            r.kind = q.kind;
            if (q.kind == Negation::kContrast) {
              r.a_end = i;
              r.b_begin = detail::clause_zh_after(text, len, i + q.bytes, q.kind);
              r.cut = r.a_end > 0 && r.b_begin < len;
            } else {
              // Prefix Chinese negation ("不要A，B" or "A，不要B"):
              const size_t after_neg = detail::clause_zh_after(text, len, i + q.bytes, q.kind);
              if (i == 0 && after_neg < len) {
                r.a_end = after_neg;
                r.b_begin = after_neg;
                r.cut = true;
              } else if (i > 0) {
                r.a_end = i;
                r.b_begin = i + q.bytes;
                r.cut = r.b_begin < len;
              }
            }
            return r;
          }
      }
      says = true;
      says_after |= after != 0;
      i += 2;
    } else if (c - '0' < 10u || (c >= 0xC3 && c < 0xF0 && c != 0xE2)) {
      says = true;
      says_after |= after != 0;
    }
  }
  if (open) end_word();
  const size_t at = before ? before : says_after ? after : 0;
  if (r.kind != Negation::kNone && at > 0) { r.cut = true; r.a_end = r.b_begin = at; }
  return r;
}

}  // namespace spinarc
