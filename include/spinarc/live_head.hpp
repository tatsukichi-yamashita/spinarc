// Spinarc v1.0 live head: a prototype-anchored, L2-regularised multinomial logistic head that learns and forgets single
// examples in well under a millisecond, for a thousand classes, too.
//
//   J(W) = sum_j -log softmax(W z_j)[y_j] + lambda/2 sum_{c active} |(W_c - u) - (W_{0,c} - u_0)|^2
//
// where z_j is the unit vector plus a constant 1 for the bias, and W_{0,c} = proto_weight * normalize(sum_{j in c} z_j)
// (0 on the bias coordinate, and 0 when class c has no examples). Pulling a row towards its prototype instead of towards 0
// keeps classes with one to three examples usable. J stays strongly convex, so unlearning has a well-defined target and
// |grad J| / lambda bounds the distance from the optimum. snapshot() subtracts shot_balance * log min(shots_c, balance_cap)
// from the bias of a class: a tool with few examples must not lose only because it has few.
//
// Every (example, class) pair is NEAR or FAR. Near pairs (the label and the top classes of the example) are kept exact.
// Far pairs are priced with int8 rows and int8 examples and enter each class through a summed gradient F_c, a mass P_c and
// a quadratic model around W_ref. Far pairs of negligible probability share one average per example (T, PT), which is the
// same vector for every class. The far field of a class is measured again once the class has moved, a slice of the examples
// per update, so that no single update pays for a whole pass.
//
// Threads: one writer owns the LiveHead. Readers use HeadSnapshot through SnapshotCell and never wait for the writer.
#pragma once
#include <atomic>
#include <functional>
#include <limits>
#include <numeric>
#include <thread>
#include "overlay.hpp"

namespace spinarc {

constexpr uint32_t kMaxClasses = 4096;
constexpr float kMaxWeight = 1e7f;             // |W|^2 <= 2 n log K / lambda at every point the solver visits, so real heads stay far below
constexpr uint64_t kMaxExampleId = 1ull << 62; // ids chosen by callers or files must leave room for the ones that follow

/// Immutable int8 copy of the head for the routing path. Holds only classes that can be routed to: `rows`, `scale` and
/// `bias` follow the order of `routable`.
struct HeadSnapshot {
  uint32_t dim = 0;
  std::vector<uint32_t> routable;  // ids of the active classes with at least one example, ascending
  std::vector<uint32_t> shots;     // live examples, by class id
  std::vector<int8_t> rows;         // routable.size() * dim
  std::vector<int32_t> row_sum128;  // 128 * sum_j row[j] per routable class
  std::vector<float> scale, bias;
  std::vector<int8_t> proto_rows;   // routable.size() * dim (INT8 unit spherical prototypes)
  std::vector<int32_t> proto_sum128;
  std::vector<float> proto_scale;

  /// `out` needs routable.size() floats. When `out_max_proto` is non-null, also computes max_c <mu_c, z> in one pass.
  void logits(const float* z, float* out, float* out_max_proto = nullptr) const noexcept {
    const size_t kr = routable.size();
    if (kr == 0) {
      if (out_max_proto) *out_max_proto = -2.f;
      return;
    }
    alignas(32) int8_t q[kMaxDim];
    const float step = quantize_i8(z, dim, q);
    alignas(32) int32_t dot[kMaxClasses];
    if (row_sum128.size() == kr) dot_i8_rows_presum(q, rows.data(), row_sum128.data(), kr, dim, dot);
    else dot_i8_rows(q, rows.data(), kr, dim, dot);
    for (size_t i = 0; i < kr; ++i) out[i] = float(dot[i]) * (step * scale[i]) + bias[i];
    if (out_max_proto) {
      float best = -2.f;
      if (proto_rows.size() == kr * dim) {
        if (proto_sum128.size() == kr) dot_i8_rows_presum(q, proto_rows.data(), proto_sum128.data(), kr, dim, dot);
        else dot_i8_rows(q, proto_rows.data(), kr, dim, dot);
        for (size_t i = 0; i < kr; ++i) best = std::max(best, float(dot[i]) * (step * proto_scale[i]));
      }
      *out_max_proto = best;
    }
  }

  float max_proto_cosine(const float* z) const noexcept {
    const size_t kr = routable.size();
    if (kr == 0 || proto_rows.size() != kr * dim) return -2.f;
    alignas(32) int8_t q[kMaxDim];
    const float step = quantize_i8(z, dim, q);
    alignas(32) int32_t dot[kMaxClasses];
    if (proto_sum128.size() == kr) dot_i8_rows_presum(q, proto_rows.data(), proto_sum128.data(), kr, dim, dot);
    else dot_i8_rows(q, proto_rows.data(), kr, dim, dot);
    float best = -2.f;
    for (size_t i = 0; i < kr; ++i) best = std::max(best, float(dot[i]) * (step * proto_scale[i]));
    return best;
  }
};

/// Read-copy-update cell with a fixed number of slots. Readers never block; they retry only if a publish happens between
/// their two loads. The writer reuses a slot only when nobody reads it. T needs a member `epoch`.
template <class T>
class SnapshotCell {
 public:
  static constexpr uint32_t kCells = 4;
  class Guard {
   public:
    explicit Guard(SnapshotCell& c) noexcept : c_(c) {
      for (;;) {
        i_ = c_.current_.load(std::memory_order_acquire);
        c_.slot_[i_].readers.fetch_add(1, std::memory_order_seq_cst);
        if (c_.current_.load(std::memory_order_seq_cst) == i_) return;
        c_.slot_[i_].readers.fetch_sub(1, std::memory_order_release);
      }
    }
    ~Guard() { c_.slot_[i_].readers.fetch_sub(1, std::memory_order_release); }
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    const T& operator*() const noexcept { return c_.slot_[i_].snap; }
    const T* operator->() const noexcept { return &c_.slot_[i_].snap; }

   private:
    SnapshotCell& c_;
    uint32_t i_;
  };

  /// Calls fill(T&) on a free slot, then makes it current. Waits only while all other slots are being read.
  template <class Fill>
  void publish(Fill&& fill) {
    const uint32_t cur = current_.load();
    for (uint32_t i = (cur + 1) % kCells;; i = (i + 1) % kCells) {
      if (i == cur) { std::this_thread::yield(); continue; }
      if (slot_[i].readers.load() != 0) continue;
      fill(slot_[i].snap);
      slot_[i].snap.epoch = ++epoch_;
      current_.store(i);
      return;
    }
  }

 private:
  struct Slot {
    alignas(64) std::atomic<uint32_t> readers{0};
    T snap;
  };
  Slot slot_[kCells];
  std::atomic<uint32_t> current_{0};
  uint64_t epoch_ = 0;
};

class LiveHead {
 public:
  struct Config {
    float lambda = 0.1f;
    float proto_weight = 4.5f;      // spherical unit prototype prior weight W_{0,c} = proto_weight * mu_c (0 disables)
    float shot_balance = 0.90f;     // uniform-prior Bayes logit offset -shot_balance * log min(shots_c, balance_cap)
    uint32_t balance_cap = 48;      // from here on, more examples count as evidence that a tool is used more
    float far_eps = 2.5e-4f;        // online, far pairs below this probability share one average instead of a term each
    float far_fine = 1.5e-5f;       // a whole pass over a class also adds what such a pair differs from that average, if more
    float min_impact_prob = 0.03f;  // minimum probability on the changed example for a mature competitor to step
    float renew_ex_drift = 0.12f;   // re-attach an example when |1 - S_ref / S| exceeds this threshold
    float renew_cls_step = 0.28f;   // re-measure the far field of a class when |W_c - Wref_c| exceeds this step
    uint32_t near = 8;              // top classes per example kept exact, besides the label
    uint32_t max_rounds = 3;        // block sweeps over the impact-filtered active clique
    uint32_t online_hot = 48;       // near pairs with a curvature term of their own in an online step (compact() uses all)
    uint32_t online_cg = 6;         // preconditioned CG iterations per online block step
    uint32_t max_pairs = 1800;      // bounds updates of huge hub classes
    float round_tol = 0.12f;        // stop when sweep gradient drops below round_tol * initial gradient
    uint32_t young_shots = 8;       // classes with fewer examples link neighbours and always step when near
    uint32_t young_links = 24;
    uint32_t young_rounds = 6;      // block sweeps while the changed class has at most young_shots examples
    uint32_t renew_examples = 2;    // most drifted examples re-attached per online update
    uint32_t renew_scan = 2048;     // examples visited per online update to re-measure the class that moved most
    float renew_ahead = 3.f;        // visit more, in proportion, once a class has moved further than this ...
    float renew_haste = 4.f;        // ... but at most this many times renew_scan
    float max_drift = 0.045f;       // add_class() rebuilds the far field when average normaliser drift exceeds this
  };
  struct CompactReport {
    double certificate = 0;  // |grad J| / lambda, an upper bound on |W - W*|
    double norm = 0;         // |W|
    uint32_t iterations = 0;
    bool converged = false;
  };

  explicit LiveHead(uint32_t dim) : LiveHead(dim, Config()) {}
  LiveHead(uint32_t dim, const Config& cfg)
      : cfg_(cfg), dim_(dim), d_(dim + 1), stride_((dim + 8) / 8 * 8), u_(stride_, 0.f), u0_(stride_, 0.f), T_(stride_, 0.f) {}

  uint32_t dim() const { return dim_; }
  uint32_t classes() const { return uint32_t(shots_.size()); }
  size_t examples() const { return slot_of_.size(); }
  uint32_t shots(uint32_t c) const { return shots_[c]; }
  bool active(uint32_t c) const { return active_[c] != 0; }
  uint32_t updates_since_compact() const { return updates_; }
  const Config& config() const { return cfg_; }

  /// Prior row of a class in the centered regularised frame: (W_{0,c} - u_0) for active classes, else zeros.
  void prior_weights(uint32_t c, float* out) const {
    for (uint32_t k = 0; k < d_; ++k) out[k] = active_[c] ? row(W0_, c)[k] - u0_[k] : 0.f;
  }

  /// Adds an empty class. It starts at the mean row, i.e. at zero in the regularised frame.
  Status add_class(uint32_t* id) {
    const uint32_t c = classes();
    if (c >= kMaxClasses) return Status::kCapacity;
    const size_t n = size_t(c) + 1;  // every size follows from the class count, which grows last
    W_.resize(n * stride_);
    Wref_.resize(n * stride_);
    W0_.resize(n * stride_, 0.f);
    psum_.resize(n * stride_, 0.0);
    F_.resize(n * stride_);
    P_.resize(n);
    lists_.resize(n);
    active_.resize(n);
    step_.resize(n);
    unsolved_.resize(n);
    cls_stamp_.resize(n, 0);
    q8_.resize(n * dim_);
    pq8_.resize(n * dim_, 0);
    r8_.resize(n * dim_);
    qsum128_.resize(n, 0);
    pqsum128_.resize(n, 0);
    rsum128_.resize(n, 0);
    qscale_.resize(n);
    pqscale_.resize(n, 0.f);
    rscale_.resize(n);
    qbias_.resize(n);
    logit_.resize(n);
    ref_logit_.resize(n);
    far_.resize(n);
    order_.reserve(n);
    shots_.push_back(0);
    for (uint32_t k = 0; k < d_; ++k) u0_[k] *= float(n_active_) / float(n_active_ + 1);
    std::copy(u_.begin(), u_.end(), row(W_, c));
    active_[c] = unsolved_[c] = 1;
    ++n_active_;
    quantize(c);
    set_reference(c);
    double drift = 0;
    scan(c, 0, uint32_t(live_.size()), &r8_[size_t(c) * dim_], rscale_[c], row(Wref_, c)[dim_], [&](uint32_t i, float l) {
      const double e = expo(l - anchor_[i]);
      sum_[i] += e;
      const float p = float(e / sum_ref_[i]);
      if (p >= cfg_.far_eps || std::fabs(p - tail_[i]) > cfg_.far_fine) add_far(c, i, p - tail_[i]);
      drift += std::fabs(1.0 - sum_ref_[i] / sum_[i]);
    });
    if (drift > double(cfg_.max_drift) * double(examples())) refresh(false);
    *id = c;
    return Status::kOk;
  }

  /// Removes a class and its examples, then re-solves. An administrative operation, not a hot one.
  Status remove_class(uint32_t c) {
    if (c >= classes() || !active_[c]) return Status::kNotFound;
    for (uint32_t i = 0; i < live_.size(); ++i)
      if (live_[i] && label_[i] == c) { detach(i); release(i); }
    active_[c] = 0;
    --n_active_;
    step_[c] = 0.f;
    if (renewal_.c == c) renewal_.c = kNone;
    std::fill_n(row(W0_, c), stride_, 0.f);
    std::fill_n(row(psum_, c), stride_, 0.0);
    quantize_proto(c);
    recompute_u0();
    float* w = row(W_, c);
    for (uint32_t k = 0; n_active_ > 0 && k < d_; ++k) u_[k] += (u_[k] - w[k]) / float(n_active_);
    if (examples() > 0) compact(1e-2f, 20);  // nothing to re-solve while a saved head is being restored
    return Status::kOk;
  }

  /// Stores an example without updating the weights. Follow a batch of these with compact().
  Status append(const float* z, float radius, uint32_t c, uint64_t* id) { return insert(z, radius, c, 0, id, nullptr, false); }

  /// Bulk onboarding fast-path helpers: pre-reserve vectors and insert classes/examples without O(K^2 D) per-item
  /// online attachments when an immediate compact() will rebuild all priors, near lists, and far fields anyway.
  void reserve_for_batch(size_t total_classes, size_t total_examples) {
    if (total_classes > classes()) {
      W_.reserve(total_classes * stride_);
      Wref_.reserve(total_classes * stride_);
      W0_.reserve(total_classes * stride_);
      psum_.reserve(total_classes * stride_);
      F_.reserve(total_classes * stride_);
      P_.reserve(total_classes);
      lists_.reserve(total_classes);
      active_.reserve(total_classes);
      step_.reserve(total_classes);
      unsolved_.reserve(total_classes);
      cls_stamp_.reserve(total_classes);
      q8_.reserve(total_classes * dim_);
      pq8_.reserve(total_classes * dim_);
      r8_.reserve(total_classes * dim_);
      qsum128_.reserve(total_classes);
      pqsum128_.reserve(total_classes);
      rsum128_.reserve(total_classes);
      qscale_.reserve(total_classes);
      pqscale_.reserve(total_classes);
      rscale_.reserve(total_classes);
      qbias_.reserve(total_classes);
      logit_.reserve(total_classes);
      ref_logit_.reserve(total_classes);
      far_.reserve(total_classes);
      order_.reserve(total_classes);
      shots_.reserve(total_classes);
    }
    if (total_examples > live_.size()) {
      Z_.reserve(total_examples * stride_);
      near_.reserve(total_examples * kNearCap);
      near_n_.reserve(total_examples);
      label_.reserve(total_examples);
      radius_.reserve(total_examples);
      anchor_.reserve(total_examples);
      tail_.reserve(total_examples);
      zq_.reserve(total_examples * dim_);
      zstep_.reserve(total_examples);
      sum_.reserve(total_examples);
      sum_ref_.reserve(total_examples);
      id_.reserve(total_examples);
      ex_stamp_.reserve(total_examples);
      live_.reserve(total_examples);
      slot_of_.reserve(total_examples);
    }
  }
  Status add_class_for_compact(uint32_t* id) {
    const uint32_t c = classes();
    if (c >= kMaxClasses) return Status::kCapacity;
    const size_t n = size_t(c) + 1;
    W_.resize(n * stride_);
    Wref_.resize(n * stride_);
    W0_.resize(n * stride_, 0.f);
    psum_.resize(n * stride_, 0.0);
    F_.resize(n * stride_);
    P_.resize(n);
    lists_.resize(n);
    active_.resize(n);
    step_.resize(n);
    unsolved_.resize(n);
    cls_stamp_.resize(n, 0);
    q8_.resize(n * dim_);
    pq8_.resize(n * dim_, 0);
    r8_.resize(n * dim_);
    qsum128_.resize(n, 0);
    pqsum128_.resize(n, 0);
    rsum128_.resize(n, 0);
    qscale_.resize(n);
    pqscale_.resize(n, 0.f);
    rscale_.resize(n);
    qbias_.resize(n);
    logit_.resize(n);
    ref_logit_.resize(n);
    far_.resize(n);
    shots_.push_back(0);
    for (uint32_t k = 0; k < d_; ++k) u0_[k] *= float(n_active_) / float(n_active_ + 1);
    std::copy(u_.begin(), u_.end(), row(W_, c));
    active_[c] = unsolved_[c] = 1;
    ++n_active_;
    step_[c] = 0.f;
    *id = c;
    return Status::kOk;
  }
  Status append_for_compact(const float* z, float radius, uint32_t c, uint64_t* id) {
    return insert(z, radius, c, 0, id, nullptr, false, false);
  }
  void prepare_priors_for_compact() {
    if (cfg_.proto_weight <= 0.f || n_active_ == 0) {
      std::fill(u0_.begin(), u0_.end(), 0.f);
      return;
    }
    for (uint32_t c = 0; c < classes(); ++c) {
      float* w0 = row(W0_, c);
      if (!active_[c] || shots_[c] == 0) {
        std::fill_n(w0, stride_, 0.f);
      } else {
        const double* ps = row(psum_, c);
        double n2 = 0.0;
        for (uint32_t k = 0; k < dim_; ++k) n2 += ps[k] * ps[k];
        const double sc = n2 > 1e-12 ? double(cfg_.proto_weight) / std::sqrt(n2) : 0.0;
        for (uint32_t k = 0; k < dim_; ++k) w0[k] = float(sc * ps[k]);
        w0[dim_] = 0.f;
      }
    }
    recompute_u0();
  }
  /// Restoring a saved head: add_class() for every class, remove_class() for the inactive ones, set_weights(), restore()
  /// for every example, resume(). The weights then are the saved ones, bit for bit; no compaction is needed.
  Status restore(const float* z, float radius, uint32_t c, uint64_t id) {
    if (id == 0) return Status::kInvalidArgument;
    return insert(z, radius, c, id, nullptr, nullptr, false);
  }
  /// Sets the row of an active class (dim values and the bias). Only before any example is stored.
  Status set_weights(uint32_t c, const float* w) {
    if (!w || c >= classes() || !active_[c] || examples() != 0 || !detail::all_within(w, d_, kMaxWeight)) return Status::kInvalidArgument;
    float* o = row(W_, c);
    for (uint32_t k = 0; k < d_; ++k) {
      u_[k] += (w[k] - o[k]) / float(n_active_);
      o[k] = w[k];
    }
    unsolved_[c] = 0;
    quantize(c);
    set_reference(c);
    return Status::kOk;
  }
  uint64_t last_id() const { return next_id_; }
  /// Continues the numbering and the update count of a saved head, so that the id of a deleted example is never given out again.
  Status resume(uint64_t last_id, uint32_t updates) {
    if (last_id < next_id_ || last_id > kMaxExampleId) return Status::kInvalidArgument;
    next_id_ = last_id;
    updates_ = updates;
    return Status::kOk;
  }

  Status learn(const float* z, float radius, uint32_t c, uint64_t* id) { return learn_as(z, radius, c, 0, id); }
  /// Learns an example under an id chosen by the caller (0: the next free one).
  Status learn_as(const float* z, float radius, uint32_t c, uint64_t want, uint64_t* id) {
    uint32_t i = 0;
    const Status st = insert(z, radius, c, want, id, &i, true);
    if (st != Status::kOk) return st;
    if (shots_[c] < cfg_.young_shots) link_neighbours(c, i);
    const bool burst = shots_[c] <= cfg_.young_shots;
    uint16_t active_clique[kNearCap];
    const uint32_t m = burst ? copy_all_near(i, active_clique) : select_impact_clique(i, near_ids(i), near_n_[i], active_clique);
    settle(active_clique, m, burst);
    return Status::kOk;
  }

  /// Removes one example. The weights move to (nearly) where they would be had it never been learned.
  Status unlearn(uint64_t id) {
    const auto it = slot_of_.find(id);
    if (it == slot_of_.end()) return Status::kNotFound;
    const uint32_t i = it->second, c = label_[i];
    const bool burst = shots_[c] <= cfg_.young_shots;
    uint16_t active_clique[kNearCap];
    const uint32_t m = burst ? copy_all_near(i, active_clique) : select_impact_clique(i, near_ids(i), near_n_[i], active_clique);
    detach(i);
    release(i);
    settle(active_clique, m, burst);
    return Status::kOk;
  }

  /// Iterates with an exact float far field until |grad J| / lambda <= rel_tol * max(|W|, 0.1), then rebuilds the int8 far
  /// field that the online updates work on. One iteration is two sweeps over all classes, then Anderson mixing with the last
  /// few iterations. The steps use the curvature of every near pair: with a cap on their number, catalogues with hundreds of
  /// examples per tool do not converge.
  CompactReport compact(float rel_tol = 1e-3f, uint32_t max_iterations = 150) {
    CompactReport r;
    boost_ = 1.f;
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c] && unsolved_[c] && shots_[c] > 0) start_at_prior(c);
    Mixer mix;
    double previous = 1e300;  // value of J
    for (;; ++r.iterations) {
      refresh(true);
      double g2 = 0, w2 = 0, value = loss_;
      for (uint32_t c = 0; c < classes(); ++c) {
        if (!active_[c]) continue;
        gradient(c, far_model(c));
        for (uint32_t k = 0; k < d_; ++k) hp_[k] = row(W_, c)[k] - (row(W0_, c)[k] - u0_[k]);
        value += 0.5 * double(cfg_.lambda) * double(dot_f32(hp_.data(), hp_.data(), d_));
        g2 += double(dot_f32(g_.data(), g_.data(), d_));
        w2 += double(dot_f32(row(W_, c), row(W_, c), d_));
      }
      r.certificate = std::sqrt(g2) / cfg_.lambda;
      r.norm = std::sqrt(w2);
      r.converged = r.certificate <= double(rel_tol) * std::max(r.norm, 0.1);
      if (r.converged || r.iterations == max_iterations) break;
      const bool worse = !(value <= previous + 1e-7 * std::fabs(previous));
      if (worse && mix.undo(W_)) continue;  // the mixture went astray: back to the plain sweeps
      // Too bold: assume more curvature. Going well: less again, or one bad moment would slow down everything after it.
      boost_ = worse ? std::min(boost_ * 4.f, 1e4f) : std::max(boost_ * 0.8f, 1.f);
      previous = value;
      mix.start(W_);
      for (int sweep = 0; sweep < 2; ++sweep)
        for (uint32_t c = 0; c < classes(); ++c)
          if (active_[c]) step(c, kAllPairs, 40);
      for (uint32_t c = 0; c < classes(); ++c)
        if (active_[c]) axpy_f32(-1.f, u_.data(), row(W_, c), d_);
      mix.finish(W_);
    }
    boost_ = 1.f;
    refresh(false);
    // Exact double-precision retained-data gradient certificate with conservative IEEE-754 rounding allowance.
    {
      std::vector<double> w0d(size_t(classes()) * d_, 0.0), u0d(d_, 0.0);
      if (cfg_.proto_weight > 0.f && n_active_ > 0) {
        for (uint32_t c = 0; c < classes(); ++c) {
          if (!active_[c] || shots_[c] == 0) continue;
          const double* ps = row(psum_, c);
          double n2 = 0.0;
          for (uint32_t k = 0; k < dim_; ++k) n2 += ps[k] * ps[k];
          const double sc = n2 > 1e-12 ? double(cfg_.proto_weight) / std::sqrt(n2) : 0.0;
          for (uint32_t k = 0; k < dim_; ++k) {
            w0d[size_t(c) * d_ + k] = sc * ps[k];
            u0d[k] += w0d[size_t(c) * d_ + k] / double(n_active_);
          }
        }
      }
      std::vector<double> gd(size_t(classes()) * d_, 0.0);
      double w2 = 0.0, g2 = 0.0;
      for (uint32_t c = 0; c < classes(); ++c) {
        if (!active_[c]) continue;
        const float* w = row(W_, c);
        for (uint32_t k = 0; k < d_; ++k) {
          const double wc = double(w[k]) - double(u_[k]);
          const double p0 = w0d[size_t(c) * d_ + k] - u0d[k];
          gd[size_t(c) * d_ + k] = double(cfg_.lambda) * (wc - p0);
          w2 += wc * wc;
        }
      }
      std::vector<uint32_t> act_cls, live_slots;
      act_cls.reserve(n_active_);
      live_slots.reserve(examples());
      for (uint32_t c = 0; c < classes(); ++c)
        if (active_[c]) act_cls.push_back(c);
      for (uint32_t i = 0; i < live_.size(); ++i)
        if (live_[i]) live_slots.push_back(i);
      const size_t ca = act_cls.size(), nl = live_slots.size();
      if (ca > 0 && nl > 0) {
        std::vector<double> wcd(ca * stride_, 0.0);
        for (size_t a = 0; a < ca; ++a) {
          const float* w = row(W_, act_cls[a]);
          double* dst = &wcd[a * stride_];
          for (uint32_t k = 0; k < d_; ++k) dst[k] = double(w[k]) - double(u_[k]);
        }
        constexpr size_t kCertBatch = 64;
        std::vector<double> zd_batch(kCertBatch * stride_, 0.0);
        std::vector<double> lg_batch(kCertBatch * ca, 0.0);
        for (size_t b0 = 0; b0 < nl; b0 += kCertBatch) {
          const size_t B = std::min(kCertBatch, nl - b0);
          for (size_t b = 0; b < B; ++b) {
            const float* z = row(Z_, live_slots[b0 + b]);
            double* zd = &zd_batch[b * stride_];
            for (uint32_t k = 0; k < dim_; ++k) zd[k] = double(z[k]);
            zd[dim_] = 1.0;
          }
          for (size_t a0 = 0; a0 < ca; a0 += 64) {
            const size_t a_end = std::min(ca, a0 + 64);
            size_t a = a0;
            for (; a + 4 <= a_end; a += 4) {
              const double *w0 = &wcd[a * stride_], *w1 = &wcd[(a + 1) * stride_],
                           *w2 = &wcd[(a + 2) * stride_], *w3 = &wcd[(a + 3) * stride_];
              for (size_t b = 0; b < B; ++b) {
                double* row_lg = &lg_batch[b * ca + a];
                dot4_f64(w0, w1, w2, w3, &zd_batch[b * stride_], d_, &row_lg[0], &row_lg[1], &row_lg[2], &row_lg[3]);
              }
            }
            for (; a < a_end; ++a) {
              const double* wa = &wcd[a * stride_];
              for (size_t b = 0; b < B; ++b) lg_batch[b * ca + a] = dot_f64(wa, &zd_batch[b * stride_], d_);
            }
          }
          for (size_t b = 0; b < B; ++b) {
            double* row_lg = &lg_batch[b * ca];
            const uint32_t y = label_[live_slots[b0 + b]];
            double mx = -1e300, s = 0.0;
            for (size_t a = 0; a < ca; ++a)
              if (row_lg[a] > mx) mx = row_lg[a];
            for (size_t a = 0; a < ca; ++a) {
              row_lg[a] = std::exp(row_lg[a] - mx);
              s += row_lg[a];
            }
            const double inv_s = 1.0 / std::max(s, 1e-300);
            for (size_t a = 0; a < ca; ++a)
              row_lg[a] = row_lg[a] * inv_s - (act_cls[a] == y ? 1.0 : 0.0);
          }
          for (size_t a = 0; a < ca; ++a) {
            double* gc = &gd[size_t(act_cls[a]) * d_];
            size_t b = 0;
            for (; b + 4 <= B; b += 4) {
              axpy4_f64(lg_batch[b * ca + a], &zd_batch[b * stride_],
                        lg_batch[(b + 1) * ca + a], &zd_batch[(b + 1) * stride_],
                        lg_batch[(b + 2) * ca + a], &zd_batch[(b + 2) * stride_],
                        lg_batch[(b + 3) * ca + a], &zd_batch[(b + 3) * stride_],
                        gc, d_);
            }
            for (; b < B; ++b) axpy_f64(lg_batch[b * ca + a], &zd_batch[b * stride_], gc, d_);
          }
        }
      }
      for (double v : gd) g2 += v * v;
      r.norm = std::sqrt(w2);
      const double eps_mach = 2.220446049250313e-16;
      const double eps_allow = 1.0 + 16.0 * eps_mach * double(examples() + d_ + classes() + 1u);
      const double add_allow = 8.0 * eps_mach * std::sqrt(double(std::max(n_active_, 1u)) * double(d_)) *
                               (double(examples()) + double(cfg_.lambda) * std::max(r.norm, 1.0) + 1.0);
      r.certificate = (std::sqrt(g2) * eps_allow + add_allow) / double(cfg_.lambda);
      r.converged = r.certificate <= double(rel_tol) * std::max(r.norm, 0.1);
    }
    updates_ = 0;
    return r;
  }

  /// Applies to this (compacted) copy whatever happened to `now` since the copy was made.
  void catch_up(const LiveHead& now) {
    uint32_t id;
    while (classes() < now.classes() && add_class(&id) == Status::kOk) {}
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c] && !now.active_[c]) remove_class(c);
    std::vector<std::pair<uint64_t, uint32_t>> todo;
    for (const auto& e : slot_of_)
      if (!now.slot_of_.count(e.first)) todo.push_back(e);
    std::sort(todo.begin(), todo.end());
    for (const auto& e : todo) unlearn(e.first);
    todo.clear();
    for (const auto& e : now.slot_of_)
      if (!slot_of_.count(e.first)) todo.push_back(e);
    std::sort(todo.begin(), todo.end());
    for (const auto& e : todo) learn_as(now.row(now.Z_, e.second), now.radius_[e.second], now.label_[e.second], e.first, nullptr);
    next_id_ = std::max(next_id_, now.next_id_);
  }

  /// Weight row of a class in the regularised frame: dim values, then the bias.
  void weights(uint32_t c, float* out) const {
    for (uint32_t k = 0; k < d_; ++k) out[k] = active_[c] ? row(W_, c)[k] - u_[k] : 0.f;
  }
  /// The row as set_weights() takes it; zeros for a removed class.
  void stored_weights(uint32_t c, float* out) const {
    for (uint32_t k = 0; k < d_; ++k) out[k] = active_[c] ? row(W_, c)[k] : 0.f;
  }

  void snapshot(HeadSnapshot& s) const {
    s.dim = dim_;
    s.shots.assign(shots_.begin(), shots_.end());
    s.routable.clear();
    s.scale.clear();
    s.bias.clear();
    s.row_sum128.clear();
    s.proto_scale.clear();
    s.proto_sum128.clear();
    const uint32_t cap = std::max(1u, cfg_.balance_cap);
    for (uint32_t c = 0; c < classes(); ++c) {
      if (!active_[c] || shots_[c] == 0) continue;
      s.routable.push_back(c);
      s.scale.push_back(qscale_[c]);
      s.row_sum128.push_back(qsum128_[c]);
      s.proto_scale.push_back(pqscale_[c]);
      s.proto_sum128.push_back(pqsum128_[c]);
      const float bal = cfg_.shot_balance > 0.f ? -cfg_.shot_balance * std::log(float(std::min(shots_[c], cap))) : 0.f;
      s.bias.push_back(qbias_[c] + bal);
    }
    const size_t kr = s.routable.size();
    s.rows.resize(kr * dim_);
    s.proto_rows.resize(kr * dim_);
    for (size_t i = 0; i < kr; ++i) {
      const uint32_t c = s.routable[i];
      std::copy_n(&q8_[size_t(c) * dim_], dim_, &s.rows[i * dim_]);
      std::copy_n(&pq8_[size_t(c) * dim_], dim_, &s.proto_rows[i * dim_]);
    }
  }

  /// Visits every live example as fn(id, class, z, radius).
  template <class Fn>
  void for_each_example(Fn&& fn) const {
    for (uint32_t i = 0; i < live_.size(); ++i)
      if (live_[i]) fn(id_[i], uint32_t(label_[i]), row(Z_, i), radius_[i]);
  }

  /// Bytes held by the writer (vectors, lists, weights), without allocator overhead.
  size_t memory_bytes() const {
    size_t b = (Z_.size() + W_.size() * 5) * sizeof(float) + q8_.size() * 2 + zq_.size() +
               live_.size() * (kNearCap * 2 + 1 + 1 + 2 + 4 + 4 + 4 + 8 + 4 + 8 + 4);
    for (const auto& l : lists_) b += l.capacity() * sizeof(Entry);
    return b;
  }

 private:
  static constexpr uint32_t kNearCap = 16;
  static constexpr size_t kMaxHot = 192, kAllPairs = ~size_t(0);
  static constexpr uint32_t kMaxRenew = 4;
  struct Entry {
    uint32_t i;  // example slot
    float l;     // its logit for this class under the current weights
  };

  /// Anderson mixing of the fixed-point iteration W <- sweeps(W): the next W is the combination of the last results whose
  /// combined change is smallest.
  class Mixer {
   public:
    void start(const std::vector<float>& W) { from_ = W; }
    void finish(std::vector<float>& W) {
      std::vector<float> res(W);
      axpy_f32(-1.f, from_.data(), res.data(), res.size());
      if (!image_.empty()) {
        if (n_ == kDepth) {
          std::rotate(dx_, dx_ + 1, dx_ + kDepth);
          std::rotate(df_, df_ + 1, df_ + kDepth);
          --n_;
        }
        dx_[n_] = W;
        df_[n_] = res;
        axpy_f32(-1.f, image_.data(), dx_[n_].data(), W.size());
        axpy_f32(-1.f, res_.data(), df_[n_].data(), W.size());
        ++n_;
      }
      image_ = W;
      res_ = std::move(res);
      double A[kDepth][kDepth + 1];
      for (uint32_t i = 0; i < n_; ++i) {
        for (uint32_t j = 0; j <= i; ++j) A[i][j] = A[j][i] = dot(df_[i], df_[j]);
        A[i][n_] = dot(df_[i], res_);
      }
      for (uint32_t i = 0; i < n_; ++i) A[i][i] *= 1.0 + 1e-6;
      for (uint32_t i = 0; i < n_; ++i) {  // Gauss-Jordan; the matrix is symmetric and positive definite
        if (!(A[i][i] > 0.0 && A[i][i] < 1e300)) { n_ = 0; return; }
        for (uint32_t j = 0; j < n_; ++j) {
          if (j == i) continue;
          const double f = A[j][i] / A[i][i];
          for (uint32_t k = i; k <= n_; ++k) A[j][k] -= f * A[i][k];
        }
      }
      for (uint32_t i = 0; i < n_; ++i) axpy_f32(float(-A[i][n_] / A[i][i]), dx_[i].data(), W.data(), W.size());
    }
    /// Restores the result of the last sweeps and forgets the history. False if there was none, so nothing was mixed.
    bool undo(std::vector<float>& W) {
      if (n_ == 0) return false;
      W = image_;
      image_.clear();
      n_ = 0;
      return true;
    }

   private:
    static constexpr uint32_t kDepth = 6;
    static double dot(const std::vector<float>& a, const std::vector<float>& b) noexcept {
      double s = 0;
      for (size_t i = 0; i < a.size(); i += 1024) s += double(dot_f32(&a[i], &b[i], std::min<size_t>(1024, a.size() - i)));
      return s;
    }
    std::vector<float> from_, image_, res_, dx_[kDepth], df_[kDepth];
    uint32_t n_ = 0;
  };

  /// The far field of one class, being measured again under a newer reference row, a few thousand examples per update.
  /// Until the scan is complete the class keeps its old terms F_ and Wref_. Slots below `next` are done: their sums already
  /// contain the class under the new row, and attach() and detach() keep both sets of terms for them.
  struct Renewal {
    uint32_t c = kNone, next = 0;
    std::vector<float> w, f;
    std::vector<int8_t> q;
    float scale = 0.f, mass = 0.f;
  };
  static constexpr uint32_t kNone = ~0u;

  template <class T>
  T* row(std::vector<T>& m, uint32_t r) { return &m[size_t(r) * stride_]; }
  template <class T>
  const T* row(const std::vector<T>& m, uint32_t r) const { return &m[size_t(r) * stride_]; }
  uint16_t* near_ids(uint32_t i) { return &near_[size_t(i) * kNearCap]; }
  const uint16_t* near_ids(uint32_t i) const { return &near_[size_t(i) * kNearCap]; }
  static double expo(float x) noexcept { return std::exp(double(std::min(x, 600.f))); }
  /// f += p * (int8 copy of example i). Reading 256 bytes instead of 1 KB matters: a pass visits every example.
  void add_z8(float p, uint32_t i, float* f) const {
    axpy_i8(p * zstep_[i], &zq_[size_t(i) * dim_], f, dim_);
    f[dim_] += p;
  }
  void add_far(uint32_t c, uint32_t i, float p) {
    add_z8(p, i, row(F_, c));
    P_[c] += p;
  }
  void add_tail(uint32_t i, float t) {
    axpy_f32(t, row(Z_, i), T_.data(), d_);
    PT_ += t;
  }
  /// Logit of example i under an int8 class row. Every far pair is priced with this function and nothing else, so what
  /// detach() removes is what attach() or renew_classes() added.
  float logit8(int32_t dot, float scale, float bias, uint32_t i) const noexcept { return float(dot) * (scale * zstep_[i]) + bias; }
  float ref_logit(uint32_t c, uint32_t i) const noexcept {
    return logit8(dot_i8(&r8_[size_t(c) * dim_], &zq_[size_t(i) * dim_], dim_), rscale_[c], row(Wref_, c)[dim_], i);
  }
  bool renewed(uint32_t c, uint32_t i) const noexcept { return c == renewal_.c && i < renewal_.next; }
  float renewed_logit(uint32_t i) const noexcept {
    return logit8(dot_i8(renewal_.q.data(), &zq_[size_t(i) * dim_], dim_), renewal_.scale, renewal_.w[dim_], i);
  }
  /// Adds (sign 1) or removes (sign -1) the far pair (c, i); `e` is exp(logit - anchor) under the row that sum_[i] uses.
  void far_pair(uint32_t c, uint32_t i, float e, float sign) {
    const float inv = float(1.0 / sum_ref_[i]);
    if (renewed(c, i)) {
      if (e * inv >= cfg_.far_eps) {
        add_z8(sign * (e * inv - tail_[i]), i, renewal_.f.data());
        renewal_.mass += sign * (e * inv - tail_[i]);
      }
      e = detail::exp_fast(ref_logit(c, i) - anchor_[i]);
    }
    if (e * inv >= cfg_.far_eps) add_far(c, i, sign * (e * inv - tail_[i]));
  }
  /// Logits of example i for all classes, under the current rows and under the reference rows.
  void all_logits(uint32_t i, bool current) {
    const int8_t* z = &zq_[size_t(i) * dim_];
    int32_t dot[64];
    for (uint32_t at = 0; at < classes(); at += 64) {
      const uint32_t n = std::min(64u, classes() - at);
      dot_i8_rows_presum(z, &r8_[size_t(at) * dim_], &rsum128_[at], n, dim_, dot);
      for (uint32_t k = 0; k < n; ++k) ref_logit_[at + k] = logit8(dot[k], rscale_[at + k], row(Wref_, at + k)[dim_], i);
    }
    if (renewal_.c != kNone && i < renewal_.next) ref_logit_[renewal_.c] = renewed_logit(i);
    if (!current) return;
    for (uint32_t c = 0; c < classes(); ++c)
      logit_[c] = step_[c] > 0.f ? logit8(dot_i8(z, &q8_[size_t(c) * dim_], dim_), qscale_[c], qbias_[c], i) : ref_logit_[c];
  }
  /// fn(i, logit) for every live example in slots [from, to) that is not near c, under the given int8 row.
  template <class Fn>
  void scan(uint32_t c, uint32_t from, uint32_t to, const int8_t* q, float scale, float bias, Fn&& fn) {
    const uint32_t stamp = next_stamp();
    for (const auto& e : lists_[c]) ex_stamp_[e.i] = stamp;
    int32_t dot[64];
    for (uint32_t at = from; at < to; at += 64) {
      const uint32_t n = std::min(64u, to - at);
      dot_i8_rows(q, &zq_[size_t(at) * dim_], n, dim_, dot);
      for (uint32_t k = 0; k < n; ++k)
        if (live_[at + k] && ex_stamp_[at + k] != stamp) fn(at + k, logit8(dot[k], scale, bias, at + k));
    }
  }
  void set_reference(uint32_t c) {
    std::copy_n(row(W_, c), stride_, row(Wref_, c));
    std::copy_n(&q8_[size_t(c) * dim_], dim_, &r8_[size_t(c) * dim_]);
    rsum128_[c] = qsum128_[c];
    rscale_[c] = qscale_[c];
    step_[c] = 0.f;
  }

  void recompute_u0() {
    std::fill(u0_.begin(), u0_.end(), 0.f);
    if (cfg_.proto_weight <= 0.f || n_active_ == 0) return;
    const float inv = 1.f / float(n_active_);
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c] && shots_[c] > 0) axpy_f32(inv, row(W0_, c), u0_.data(), dim_);
  }

  /// The first example puts the row of its class at the prior; from the mean row the solver would need many steps to get there.
  void start_at_prior(uint32_t c) {
    float* w = row(W_, c);
    const float own = float(n_active_) / float(std::max(2u, n_active_) - 1);  // the mean row moves along by 1 / n of the change
    for (uint32_t k = 0; k < d_; ++k) hp_[k] = own * ((row(W0_, c)[k] - u0_[k]) - (w[k] - u_[k]));
    axpy_f32(1.f, hp_.data(), w, d_);
    axpy_f32(1.f / float(n_active_), hp_.data(), u_.data(), d_);
    step_[c] += std::sqrt(dot_f32(hp_.data(), hp_.data(), d_));
    unsolved_[c] = 0;
    for (Entry& e : lists_[c]) {  // a class without examples can still be near some
      const float l = dot_f32(w, row(Z_, e.i), d_);
      sum_[e.i] = std::max(sum_[e.i] - expo(e.l - anchor_[e.i]), 1e-300) + expo(l - anchor_[e.i]);
      e.l = l;
    }
    quantize(c);
  }

  void update_prior(uint32_t c) {
    if (cfg_.proto_weight <= 0.f) return;
    float* w0 = row(W0_, c);
    const float inv = 1.f / float(std::max(1u, n_active_));
    if (active_[c]) axpy_f32(-inv, w0, u0_.data(), dim_);
    if (!active_[c] || shots_[c] == 0) {
      std::fill_n(w0, stride_, 0.f);
    } else {
      const double* ps = row(psum_, c);
      double n2 = 0.0;
      for (uint32_t k = 0; k < dim_; ++k) n2 += ps[k] * ps[k];
      const double sc = n2 > 1e-12 ? double(cfg_.proto_weight) / std::sqrt(n2) : 0.0;
      for (uint32_t k = 0; k < dim_; ++k) w0[k] = float(sc * ps[k]);
      w0[dim_] = 0.f;
      axpy_f32(inv, w0, u0_.data(), dim_);
    }
  }

  uint32_t copy_all_near(uint32_t i, uint16_t* out) const {
    const uint32_t n = near_n_[i];
    std::copy_n(near_ids(i), n, out);
    return n;
  }

  /// Filters the near classes of changed example i to those whose gradient actually moved noticeably:
  /// always the true label, any young class (< young_shots), the strongest competitor, and up to 3 competitors
  /// with probability >= min_impact_prob.
  uint32_t select_impact_clique(uint32_t i, const uint16_t* ids, uint32_t n, uint16_t* out) const {
    if (n == 0) return 0;
    const float* z = row(Z_, i);
    const double inv_s = 1.0 / std::max(sum_[i], 1e-300);
    const float anc = anchor_[i];
    uint32_t m = 0;
    std::pair<float, uint16_t> comp[kNearCap];
    uint32_t nc = 0;
    for (uint32_t q = 0; q < n; ++q) {
      const uint16_t c = ids[q];
      if (c == label_[i] || shots_[c] < cfg_.young_shots) {
        out[m++] = c;
      } else {
        const float p = float(expo(dot_f32(row(W_, c), z, d_) - anc) * inv_s);
        comp[nc++] = {p, c};
      }
    }
    if (nc > 0) {
      std::sort(comp, comp + nc, [](const auto& a, const auto& b) { return a.first > b.first; });
      uint32_t added = 0;
      for (uint32_t q = 0; q < nc && added < 4; ++q) {
        if (q == 0 || comp[q].first >= cfg_.min_impact_prob) {
          out[m++] = comp[q].second;
          ++added;
        }
      }
    }
    return m;
  }

  Status insert(const float* z, float radius, uint32_t c, uint64_t want, uint64_t* id, uint32_t* slot, bool solve,
                bool attach_now = true) {
    if (c >= classes() || !active_[c]) return Status::kNotFound;
    if (!z || want > kMaxExampleId || !detail::all_within(z, dim_, 1.01f) || dot_f32(z, z, dim_) > 1.02f) return Status::kInvalidArgument;
    if (!detail::all_within(&radius, 1, 1e30f) || radius < 0.f) return Status::kInvalidArgument;
    if (examples() >= kMaxExamples || next_id_ >= kMaxExampleId) return Status::kCapacity;
    if (want != 0 && slot_of_.count(want)) return Status::kDuplicate;
    uint32_t i;
    if (!free_.empty()) {
      i = free_.back();
      free_.pop_back();
    } else {
      i = uint32_t(live_.size());
      const size_t n = size_t(i) + 1;
      Z_.resize(n * stride_);
      near_.resize(n * kNearCap);
      near_n_.resize(n);
      label_.resize(n);
      radius_.resize(n);
      anchor_.resize(n);
      tail_.resize(n);
      zq_.resize(n * dim_);
      zstep_.resize(n);
      sum_.resize(n);
      sum_ref_.resize(n);
      id_.resize(n);
      ex_stamp_.resize(n, 0);
      live_.push_back(0);
    }
    std::copy_n(z, dim_, row(Z_, i));
    row(Z_, i)[dim_] = 1.f;
    zstep_[i] = quantize_i8(z, dim_, &zq_[size_t(i) * dim_]);
    label_[i] = uint16_t(c);
    radius_[i] = radius;
    live_[i] = 1;
    id_[i] = want ? want : next_id_ + 1;
    next_id_ = std::max(next_id_, id_[i]);
    slot_of_.emplace(id_[i], i);
    ++shots_[c];
    {
      double* ps = row(psum_, c);
      for (uint32_t k = 0; k < dim_; ++k) ps[k] += double(z[k]);
      if (attach_now) {
        quantize_proto(c);
        if (cfg_.proto_weight > 0.f) update_prior(c);
      }
    }
    if (attach_now) {
      if (solve && shots_[c] == 1) start_at_prior(c);
      attach(i, kOnline);
    } else {
      near_n_[i] = 0;
      anchor_[i] = 0.f;
      tail_[i] = 0.f;
      sum_[i] = sum_ref_[i] = 1.0;
    }
    if (id) *id = id_[i];
    if (slot) *slot = i;
    return Status::kOk;
  }

  void release(uint32_t i) {
    const uint32_t c = label_[i];
    slot_of_.erase(id_[i]);
    --shots_[c];
    {
      double* ps = row(psum_, c);
      if (shots_[c] == 0) std::fill_n(ps, stride_, 0.0);
      else for (uint32_t k = 0; k < dim_; ++k) ps[k] -= double(row(Z_, i)[k]);
      quantize_proto(c);
      if (cfg_.proto_weight > 0.f) update_prior(c);
    }
    live_[i] = 0;
    std::fill_n(row(Z_, i), stride_, 0.f);  // a forgotten example leaves no vector behind
    std::fill_n(&zq_[size_t(i) * dim_], dim_, int8_t(0));
    free_.push_back(i);
  }

  enum How { kExact, kWhole, kOnline };
  /// Splits the classes of example i into near and far and adds its contributions. kExact: float logits and a term for
  /// every far pair; only compact() uses it. Else far logits come from the int8 rows, a far pair gets its own term if
  /// its probability is at least far_eps, and the rest of the example's far mass is spread evenly over the other classes:
  /// that part is the same vector T for every class, so it costs one addition instead of K. A class that systematically
  /// lies above or below that average would be off. So the passes that visit all pairs of a class anyway (kWhole, and
  /// renew_classes()) add the difference; it is not tracked per example, stays until the next pass, and is < far_eps each.
  void attach(uint32_t i, How how) {
    const bool exact = how == kExact;
    const float* z = row(Z_, i);
    order_.clear();
    if (exact) for (uint32_t c = 0; c < classes(); ++c) logit_[c] = ref_logit_[c] = active_[c] ? dot_f32(row(W_, c), z, d_) : 0.f;
    else all_logits(i, true);
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c] && c != label_[i]) order_.push_back(uint16_t(c));
    const size_t k = std::min<size_t>(cfg_.near, std::min<size_t>(order_.size(), kNearCap - 4)), far = order_.size() - k;
    partition_top_near(k);
    near_ids(i)[0] = label_[i];
    std::copy_n(order_.begin(), k, near_ids(i) + 1);
    near_n_[i] = uint8_t(k + 1);
    float mx = -1e30f;
    for (uint32_t q = 0; q <= k; ++q) {
      const uint32_t c = near_ids(i)[q];
      if (!exact) logit_[c] = dot_f32(row(W_, c), z, d_);
      mx = std::max(mx, logit_[c]);
      lists_[c].push_back({i, logit_[c]});
    }
    for (size_t q = 0; q < far; ++q) mx = std::max(mx, far_[q] = ref_logit_[order_[k + q]]);
    double s = detail::exp_all(far_.data(), far, mx, 1.f, far_.data());
    for (uint32_t q = 0; q <= k; ++q) s += expo(logit_[near_ids(i)[q]] - mx);
    anchor_[i] = mx;
    sum_[i] = sum_ref_[i] = s;
    if (exact) loss_ += std::log(s) + double(mx - logit_[label_[i]]);
    const float inv = float(1.0 / s), eps = exact ? 0.f : cfg_.far_eps;
    double tail = 0;
    size_t pooled = 0;
    for (size_t q = 0; q < far; ++q)
      if (far_[q] * inv < eps) { tail += double(far_[q]); ++pooled; }
    const float t = tail_[i] = pooled ? float(tail / s / double(pooled)) : 0.f;
    for (size_t q = 0; q < far; ++q)
      if (exact) {
        axpy_f32(far_[q] * inv, z, row(F_, order_[k + q]), d_);
        P_[order_[k + q]] += far_[q] * inv;
      } else if (far_[q] * inv >= eps || renewed(order_[k + q], i)) far_pair(order_[k + q], i, far_[q], 1.f);
      else if (how == kWhole && std::fabs(far_[q] * inv - t) > cfg_.far_fine) add_far(order_[k + q], i, far_[q] * inv - t);
    add_tail(i, t);
  }

  /// Removes exactly what attach(), renew_classes() and link_neighbours() added.
  void detach(uint32_t i) {
    const uint32_t stamp = next_stamp();
    for (uint32_t q = 0; q < near_n_[i]; ++q) {
      const uint16_t c = near_ids(i)[q];
      cls_stamp_[c] = stamp;
      auto& l = lists_[c];
      for (size_t e = 0; e < l.size(); ++e)
        if (l[e].i == i) { l[e] = l.back(); l.pop_back(); break; }
    }
    near_n_[i] = 0;
    all_logits(i, false);
    order_.clear();
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c] && cls_stamp_[c] != stamp) { far_[order_.size()] = ref_logit_[c]; order_.push_back(uint16_t(c)); }
    detail::exp_all(far_.data(), order_.size(), anchor_[i], 1.f, far_.data());
    const float inv = float(1.0 / sum_ref_[i]);
    for (size_t q = 0; q < order_.size(); ++q)
      if (far_[q] * inv >= cfg_.far_eps || renewed(order_[q], i)) far_pair(order_[q], i, far_[q], -1.f);
    add_tail(i, -tail_[i]);
  }

  /// A class with few examples still moves a lot, so pairs that were negligible can stop being so. Make the examples
  /// closest to the new one near.
  void link_neighbours(uint32_t c, uint32_t i) {
    const uint32_t stamp = next_stamp();
    for (const auto& e : lists_[c]) ex_stamp_[e.i] = stamp;
    cand_.clear();
    int32_t dot[64];
    for (uint32_t at = 0; at < live_.size(); at += 64) {
      const uint32_t n = std::min(64u, uint32_t(live_.size()) - at);
      dot_i8_rows(&zq_[size_t(i) * dim_], &zq_[size_t(at) * dim_], n, dim_, dot);
      for (uint32_t j = at; j < at + n; ++j)
        if (live_[j] && j != i && near_n_[j] < kNearCap && ex_stamp_[j] != stamp) cand_.push_back({float(dot[j - at]) * zstep_[j], j});
    }
    const size_t k = std::min<size_t>(cfg_.young_links, cand_.size());
    std::partial_sort(cand_.begin(), cand_.begin() + std::ptrdiff_t(k), cand_.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    for (size_t q = 0; q < k; ++q) {
      const uint32_t j = cand_[q].second;
      const float l = dot_f32(row(W_, c), row(Z_, j), d_), was = detail::exp_fast((renewed(c, j) ? renewed_logit(j) : ref_logit(c, j)) - anchor_[j]);
      far_pair(c, j, was, -1.f);
      sum_[j] = std::max(sum_[j] - double(was), 1e-300) + expo(l - anchor_[j]);
      near_ids(j)[near_n_[j]++] = uint16_t(c);
      lists_[c].push_back({j, l});
    }
  }

  /// Attaches the examples again whose partition sum has drifted furthest beyond renew_ex_drift.
  void renew_worst_examples(bool burst) {
    cand_.clear();
    const double thr = burst ? 0.02 : double(cfg_.renew_ex_drift);
    for (uint32_t i = 0; i < live_.size(); ++i) {
      const double s = sum_[i], diff = std::fabs(s - sum_ref_[i]);
      if (diff > thr * s && live_[i]) cand_.push_back({float(diff / s), i});
    }
    const size_t k = std::min<size_t>(burst ? std::max<size_t>(4, cfg_.renew_examples) : size_t(cfg_.renew_examples), cand_.size());
    std::partial_sort(cand_.begin(), cand_.begin() + std::ptrdiff_t(k), cand_.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    for (size_t q = 0; q < k; ++q) {
      detach(cand_[q].second);
      attach(cand_[q].second, kOnline);
    }
  }

  /// Continues the renewal in progress, or starts one for the class that has moved furthest since its far field was
  /// measured, until `renew_scan` examples have been visited. step_ bounds the movement from above. Returns the classes that
  /// were completed.
  uint32_t renew_classes(bool burst, uint16_t* done) {
    const float thr = burst ? cfg_.renew_cls_step * 0.25f : cfg_.renew_cls_step;
    const uint32_t slots = uint32_t(live_.size());
    uint32_t n = 0;
    Renewal& r = renewal_;
    // The further a class is from its reference, the worse its quadratic model, so a backlog buys more scanning.
    const float behind = *std::max_element(step_.begin(), step_.end()) / cfg_.renew_ahead;
    for (int64_t budget = int64_t(float(cfg_.renew_scan) * std::min(std::max(behind, 1.f), cfg_.renew_haste)); budget > 0 && n < kMaxRenew;) {
      if (r.c == kNone) {
        const uint32_t c = uint32_t(std::max_element(step_.begin(), step_.end()) - step_.begin());
        if (!(step_[c] > thr)) break;
        step_[c] = active_[c] ? std::sqrt(diff_norm2_f32(row(W_, c), row(Wref_, c), d_)) : 0.f;
        budget -= 16;
        if (!(step_[c] > thr)) continue;
        r.c = c;
        r.next = 0;
        r.w.assign(row(W_, c), row(W_, c) + stride_);
        r.q.assign(q8_.begin() + std::ptrdiff_t(size_t(c) * dim_), q8_.begin() + std::ptrdiff_t(size_t(c + 1) * dim_));
        r.scale = qscale_[c];
        r.f.assign(stride_, 0.f);
        r.mass = 0.f;
      }
      const uint32_t c = r.c, from = r.next, to = uint32_t(std::min<int64_t>(slots, from + std::max<int64_t>(budget, 256)));
      far_.resize(std::max<size_t>(far_.size(), to - from));
      scan(c, from, to, &r8_[size_t(c) * dim_], rscale_[c], row(Wref_, c)[dim_], [&](uint32_t i, float l) { far_[i - from] = l; });
      scan(c, from, to, r.q.data(), r.scale, r.w[dim_], [&](uint32_t i, float l) {
        const float was = far_[i - from] - anchor_[i], is = l - anchor_[i];
        float p = 0.f;
        if (std::max(was, is) > -13.8f) {  // else below 1e-6 of the sum before and after
          const float now = detail::exp_fast(is);
          sum_[i] = std::max(sum_[i] - double(detail::exp_fast(was)), 1e-300) + double(now);
          p = now * float(1.0 / sum_ref_[i]);
        }
        const float own = p - tail_[i];
        if (p >= cfg_.far_eps || std::fabs(own) > cfg_.far_fine) {
          add_z8(own, i, r.f.data());
          r.mass += own;
        }
      });
      r.next = to;
      budget -= to - from;
      if (to < slots) break;
      std::copy_n(r.f.begin(), stride_, row(F_, c));
      P_[c] = r.mass;
      std::copy_n(r.w.begin(), stride_, row(Wref_, c));
      std::copy_n(r.q.begin(), dim_, &r8_[size_t(c) * dim_]);
      rsum128_[c] = row_sum128_i8(r.q.data(), dim_);
      rscale_[c] = r.scale;
      step_[c] = std::sqrt(diff_norm2_f32(row(W_, c), row(Wref_, c), d_));
      r.c = kNone;
      done[n++] = uint16_t(c);
    }
    return n;
  }

  /// Fresh near sets, fresh far field, reference = current weights, mean row removed.
  /// When `exact` is true (compact()), reconstructs prototype sums in double precision from surviving examples ordered by id_,
  /// guaranteeing history-independent and deletion-order-invariant priors W0_.
  void refresh(bool exact) {
    if (exact) {
      std::fill(psum_.begin(), psum_.end(), 0.0);
      std::vector<uint32_t> surv;
      surv.reserve(examples());
      for (uint32_t i = 0; i < live_.size(); ++i)
        if (live_[i]) surv.push_back(i);
      std::sort(surv.begin(), surv.end(), [&](uint32_t a, uint32_t b) { return id_[a] < id_[b]; });
      for (uint32_t i : surv) {
        double* ps = row(psum_, label_[i]);
        const float* z = row(Z_, i);
        for (uint32_t k = 0; k < dim_; ++k) ps[k] += double(z[k]);
      }
      for (uint32_t c = 0; c < classes(); ++c) {
        quantize_proto(c);
        float* w0 = row(W0_, c);
        if (!active_[c] || shots_[c] == 0 || cfg_.proto_weight <= 0.f) {
          std::fill_n(w0, stride_, 0.f);
        } else {
          const double* ps = row(psum_, c);
          double n2 = 0.0;
          for (uint32_t k = 0; k < dim_; ++k) n2 += ps[k] * ps[k];
          const double sc = n2 > 1e-12 ? double(cfg_.proto_weight) / std::sqrt(n2) : 0.0;
          for (uint32_t k = 0; k < dim_; ++k) w0[k] = float(sc * ps[k]);
          w0[dim_] = 0.f;
        }
      }
    }
    for (uint32_t k = 0; k < d_; ++k) {
      double m = 0;
      for (uint32_t c = 0; c < classes(); ++c) m += active_[c] ? double(row(W_, c)[k]) : 0.0;
      u_[k] = float(m / double(std::max(n_active_, 1u)));
    }
    recompute_u0();
    for (uint32_t c = 0; c < classes(); ++c) {
      lists_[c].clear();
      P_[c] = 0.f;
      if (active_[c]) axpy_f32(-1.f, u_.data(), row(W_, c), d_);
      if (!exact) quantize(c);
      set_reference(c);
    }
    std::fill(u_.begin(), u_.end(), 0.f);
    std::fill(F_.begin(), F_.end(), 0.f);
    std::fill(T_.begin(), T_.end(), 0.f);
    PT_ = 0.f;
    loss_ = 0;
    renewal_.c = kNone;
    if (exact && examples() >= 16 && n_active_ >= 16) {
      refresh_exact_tiled();
    } else {
      for (uint32_t i = 0; i < live_.size(); ++i)
        if (live_[i]) attach(i, exact ? kExact : kWhole);
    }
  }

  /// Places the top-k highest-logit classes of strictly-ascending `order_` at `order_[0..k)` (tie-breaking toward smaller
  /// class IDs) and keeps the remaining far classes in ascending cache-friendly order at `order_[k..end)`.
  void partition_top_near(size_t k) {
    if (k == 0) return;
    const size_t m_all = order_.size();
    if (k <= 16 && k < m_all) {
      float top_l[16];
      uint16_t top_c[16];
      for (size_t q = 0; q < k; ++q) {
        const uint16_t c = order_[q];
        const float lc = logit_[c];
        size_t pos = q;
        while (pos > 0 && lc > top_l[pos - 1]) {
          top_l[pos] = top_l[pos - 1];
          top_c[pos] = top_c[pos - 1];
          --pos;
        }
        top_l[pos] = lc;
        top_c[pos] = c;
      }
      for (size_t idx = k; idx < m_all; ++idx) {
        const uint16_t c = order_[idx];
        const float lc = logit_[c];
        if (lc <= top_l[k - 1]) continue;  // ascending c cannot win ties against earlier IDs
        size_t pos = k - 1;
        while (pos > 0 && lc > top_l[pos - 1]) {
          top_l[pos] = top_l[pos - 1];
          top_c[pos] = top_c[pos - 1];
          --pos;
        }
        top_l[pos] = lc;
        top_c[pos] = c;
      }
      const uint32_t stamp = next_stamp();
      for (size_t q = 0; q < k; ++q) cls_stamp_[top_c[q]] = stamp;
      size_t dst = m_all;
      for (size_t src = m_all; src-- > 0;) {
        const uint16_t c = order_[src];
        if (cls_stamp_[c] != stamp) order_[--dst] = c;
      }
      for (size_t q = 0; q < k; ++q) order_[q] = top_c[q];
      return;
    }
    const auto higher = [&](uint16_t a, uint16_t b) { return logit_[a] != logit_[b] ? logit_[a] > logit_[b] : a < b; };
    std::partial_sort(order_.begin(), order_.begin() + std::ptrdiff_t(k), order_.end(), higher);
  }

  /// Cache-tiled exact far-field attachment for compact(): evaluates W * Z^T and accumulates F = P_far^T * Z in 64-example
  /// L2-resident batches using 4-way FMA micro-kernels, cutting L3/DRAM traffic by >50x on multi-thousand-class catalogs.
  void refresh_exact_tiled() {
    std::vector<uint32_t> act_cls, live_slots;
    act_cls.reserve(n_active_);
    live_slots.reserve(examples());
    for (uint32_t c = 0; c < classes(); ++c)
      if (active_[c]) act_cls.push_back(c);
    for (uint32_t i = 0; i < live_.size(); ++i)
      if (live_[i]) live_slots.push_back(i);
    const size_t ca = act_cls.size(), nl = live_slots.size();
    if (ca == 0 || nl == 0) return;
    std::vector<uint32_t> cls_to_a(classes(), 0);
    for (size_t a = 0; a < ca; ++a) cls_to_a[act_cls[a]] = uint32_t(a);

    constexpr size_t kExBatch = 64;
    batch_mat_.resize(kExBatch * ca);
    far_.resize(std::max(far_.size(), ca));

    for (size_t b0 = 0; b0 < nl; b0 += kExBatch) {
      const size_t B = std::min(kExBatch, nl - b0);
      for (size_t a0 = 0; a0 < ca; a0 += 64) {
        const size_t a_end = std::min(ca, a0 + 64);
        size_t a = a0;
        for (; a + 4 <= a_end; a += 4) {
          const float *w0 = row(W_, act_cls[a]), *w1 = row(W_, act_cls[a + 1]),
                      *w2 = row(W_, act_cls[a + 2]), *w3 = row(W_, act_cls[a + 3]);
          for (size_t b = 0; b < B; ++b) {
            float* dst = &batch_mat_[b * ca + a];
            dot4_f32(w0, w1, w2, w3, row(Z_, live_slots[b0 + b]), d_, &dst[0], &dst[1], &dst[2], &dst[3]);
          }
        }
        for (; a < a_end; ++a) {
          const float* wa = row(W_, act_cls[a]);
          for (size_t b = 0; b < B; ++b) batch_mat_[b * ca + a] = dot_f32(wa, row(Z_, live_slots[b0 + b]), d_);
        }
      }

      for (size_t b = 0; b < B; ++b) {
        const uint32_t i = live_slots[b0 + b], y = label_[i];
        float* row_l = &batch_mat_[b * ca];
        order_.clear();
        float label_logit = 0.f;
        for (size_t a = 0; a < ca; ++a) {
          const uint32_t c = act_cls[a];
          logit_[c] = ref_logit_[c] = row_l[a];
          if (c == y) label_logit = row_l[a];
          else order_.push_back(uint16_t(c));
        }
        const size_t k = std::min<size_t>(cfg_.near, std::min<size_t>(order_.size(), kNearCap - 4));
        const size_t far = order_.size() - k;
        partition_top_near(k);
        near_ids(i)[0] = uint16_t(y);
        std::copy_n(order_.begin(), k, near_ids(i) + 1);
        near_n_[i] = uint8_t(k + 1);

        const uint32_t stamp = next_stamp();
        float mx = -1e30f;
        for (size_t q = 0; q <= k; ++q) {
          const uint32_t c = near_ids(i)[q];
          cls_stamp_[c] = stamp;
          mx = std::max(mx, logit_[c]);
          lists_[c].push_back({i, logit_[c]});
        }
        for (size_t q = 0; q < far; ++q) mx = std::max(mx, far_[q] = ref_logit_[order_[k + q]]);
        double s = detail::exp_all(far_.data(), far, mx, 1.f, far_.data());
        for (size_t q = 0; q <= k; ++q) s += expo(logit_[near_ids(i)[q]] - mx);
        anchor_[i] = mx;
        sum_[i] = sum_ref_[i] = s;
        loss_ += std::log(s) + double(mx - label_logit);
        tail_[i] = 0.f;
        const float inv = float(1.0 / s);
        std::fill_n(row_l, ca, 0.f);
        for (size_t q = 0; q < far; ++q) row_l[cls_to_a[order_[k + q]]] = far_[q] * inv;
      }

      float pfs[kExBatch];
      const float* zs[kExBatch];
      for (size_t a = 0; a < ca; ++a) {
        const uint32_t c = act_cls[a];
        float* fc = row(F_, c);
        float p_acc = P_[c];
        size_t nz = 0;
        for (size_t b = 0; b < B; ++b) {
          const float pf = batch_mat_[b * ca + a];
          if (pf != 0.f) {
            pfs[nz] = pf;
            zs[nz] = row(Z_, live_slots[b0 + b]);
            ++nz;
            p_acc += pf;
          }
        }
        P_[c] = p_acc;
        size_t m = 0;
        for (; m + 4 <= nz; m += 4)
          axpy4_f32(pfs[m], zs[m], pfs[m + 1], zs[m + 1], pfs[m + 2], zs[m + 2], pfs[m + 3], zs[m + 3], fc, d_);
        for (; m < nz; ++m) axpy_f32(pfs[m], zs[m], fc, d_);
      }
    }
  }

  /// Quadratic model of the far field of class c around Wref_c. far_g_ = F_c + T is its gradient there, P_c + PT its mass M;
  /// the curvature is iso * I (weights only) + rank1 * far_g_ far_g_'. `boost_` > 1 makes it conservative.
  struct FarModel { float iso = 0.f, rank1 = 0.f; };
  FarModel far_model(uint32_t c) {
    const float *f = row(F_, c), mass = P_[c] + PT_;
    for (uint32_t k = 0; k < d_; ++k) far_g_[k] = f[k] + T_[k];
    if (mass < 1e-9f) return {};
    return {boost_ * std::max(0.f, mass - dot_f32(far_g_.data(), far_g_.data(), dim_) / mass) / float(dim_), boost_ / mass};
  }

  /// g_ = gradient of J for class c; prob_[e] = probability of entry e; rest_[e] = S_i - exp(l_{i,c} - anchor_i). Needs
  /// far_model(c). T counts the near examples of c too, hence the `- tail_[i]` below.
  void gradient(uint32_t c, const FarModel& m) {
    const float *w = row(W_, c), *wr = row(Wref_, c), *w0 = row(W0_, c);
    float along = 0.f;
    for (uint32_t k = 0; k < d_; ++k) {
      const float moved = w[k] - wr[k];
      along += far_g_[k] * moved;
      g_[k] = cfg_.lambda * ((w[k] - u_[k]) - (w0[k] - u0_[k])) + far_g_[k] + (k < dim_ ? m.iso * moved : 0.f);
    }
    axpy_f32(m.rank1 * along, far_g_.data(), g_.data(), d_);
    const auto& l = lists_[c];
    prob_.resize(l.size());
    rest_.resize(l.size());
    for (size_t e = 0; e < l.size(); ++e) {
      const uint32_t i = l[e].i;
      const double ex = expo(l[e].l - anchor_[i]);
      rest_[e] = std::max(sum_[i] - ex, 1e-300);
      prob_[e] = float(ex / sum_[i]);
      axpy_f32(prob_[e] - (label_[i] == c ? 1.f : 0.f) - tail_[i], row(Z_, i), g_.data(), d_);
    }
  }

  /// One Newton step for the row of class c with an exact line search. Returns |gradient|^2 before the step.
  double step(uint32_t c, size_t max_hot, int max_cg, double skip_g2 = 1e-14) {
    const FarModel m = far_model(c);
    gradient(c, m);
    const auto& l = lists_[c];
    const double g2 = double(dot_f32(g_.data(), g_.data(), d_));
    if (g2 < skip_g2) return g2;
    hot_.clear();
    float rest = 0.f;  // curvature of the near pairs that get no term of their own
    for (size_t e = 0; e < l.size(); ++e) {
      const float v = prob_[e] * (1.f - prob_[e]);
      if (v > 2e-3f) hot_.push_back({v, l[e].i}); else rest += v;
    }
    if (hot_.size() > max_hot) {
      std::nth_element(hot_.begin(), hot_.begin() + std::ptrdiff_t(max_hot), hot_.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      for (size_t e = max_hot; e < hot_.size(); ++e) rest += hot_[e].first;
      hot_.resize(max_hot);
    }
    const float reg = cfg_.lambda * (1.f - 1.f / float(std::max(2u, n_active_)));
    const float dw = reg + m.iso + rest / float(dim_), db = reg + rest;
    std::fill(dir_.begin(), dir_.end(), 0.f);
    for (uint32_t k = 0; k < d_; ++k) res_[k] = -g_[k];
    for (uint32_t k = 0; k < d_; ++k) p_[k] = res_[k] / (k < dim_ ? dw : db);
    double rz = double(dot_f32(res_.data(), p_.data(), d_));
    const double stop = rz * 1e-2;
    for (int it = 0; it < max_cg && rz > stop; ++it) {
      for (uint32_t k = 0; k < d_; ++k) hp_[k] = p_[k] * (k < dim_ ? dw : db);
      for (const auto& h : hot_) {
        const float* z = row(Z_, h.second);
        axpy_f32(h.first * dot_f32(z, p_.data(), d_), z, hp_.data(), d_);
      }
      axpy_f32(m.rank1 * dot_f32(far_g_.data(), p_.data(), d_), far_g_.data(), hp_.data(), d_);
      const double php = double(dot_f32(p_.data(), hp_.data(), d_));
      if (!(php > 0)) break;
      const float a = float(rz / php);
      axpy_f32(a, p_.data(), dir_.data(), d_);
      axpy_f32(-a, hp_.data(), res_.data(), d_);
      double nz = 0;
      for (uint32_t k = 0; k < d_; ++k) nz += double(res_[k]) * res_[k] / (k < dim_ ? dw : db);
      const float beta = float(nz / rz);
      for (uint32_t k = 0; k < d_; ++k) p_[k] = res_[k] / (k < dim_ ? dw : db) + beta * p_[k];
      rz = nz;
    }
    const double fd = double(dot_f32(far_g_.data(), dir_.data(), d_));
    const double q2 = double(reg) * dot_f32(dir_.data(), dir_.data(), d_) + double(m.iso) * dot_f32(dir_.data(), dir_.data(), dim_) + m.rank1 * fd * fd;
    double slope = double(dot_f32(g_.data(), dir_.data(), d_)), near0 = 0;
    if (!(slope < 0)) return g2;
    unsolved_[c] = 0;
    delta_.resize(l.size());
    for (size_t e = 0; e < l.size(); ++e) {
      const uint32_t i = l[e].i;
      delta_[e] = dot_f32(row(Z_, i), dir_.data(), d_);
      near0 += double(prob_[e] - (label_[i] == c ? 1.f : 0.f)) * delta_[e];
    }
    const double q1 = slope - near0;
    double t = 1, lo = 0, hi = 1e9;
    for (int it = 0; it < 12; ++it) {
      double f1 = q1 + t * q2, f2 = q2;
      for (size_t e = 0; e < l.size(); ++e) {
        const uint32_t i = l[e].i;
        const double p = 1.0 / (1.0 + rest_[e] * std::exp(-(double(l[e].l - anchor_[i]) + t * delta_[e])));
        f1 += (p - (label_[i] == c ? 1.0 : 0.0)) * delta_[e];
        f2 += p * (1 - p) * double(delta_[e]) * delta_[e];
      }
      if (std::fabs(f1) <= -0.05 * slope) break;
      (f1 > 0 ? hi : lo) = t;
      double next = t - f1 / f2;
      if (!(next > lo && next < hi)) next = hi < 1e9 ? 0.5 * (lo + hi) : 2 * t;
      t = next;
    }
    const float tf = float(t);
    axpy_f32(tf, dir_.data(), row(W_, c), d_);
    axpy_f32(tf / float(n_active_), dir_.data(), u_.data(), d_);
    step_[c] += std::fabs(tf) * std::sqrt(dot_f32(dir_.data(), dir_.data(), d_));
    for (size_t e = 0; e < l.size(); ++e) {
      Entry& x = lists_[c][e];
      x.l += tf * delta_[e];
      sum_[x.i] = rest_[e] + expo(x.l - anchor_[x.i]);
    }
    return g2;
  }

  /// Sweeps over the impact-filtered active clique of a changed example, the classes whose far field was just measured, and
  /// one or two classes in rotation.
  void settle(const uint16_t* ids, uint32_t n, bool burst = false) {
    renew_worst_examples(burst);
    uint16_t todo[kNearCap + kMaxRenew + 2], done[kMaxRenew];
    uint32_t m = 0;
    const auto add = [&](uint32_t c) { if (std::find(todo, todo + m, uint16_t(c)) == todo + m) todo[m++] = uint16_t(c); };
    for (uint32_t q = 0; q < n; ++q) add(ids[q]);
    const uint32_t nr = renew_classes(burst, done);
    for (uint32_t q = 0; q < nr; ++q) add(done[q]);
    for (uint32_t tries = 0, want = burst ? 2 : ~updates_ & 1u; tries < classes() && want > 0; ++tries) {
      rotate_ = (rotate_ + 1) % classes();
      if (active_[rotate_]) { add(rotate_); --want; }
    }
    double first = 0;
    size_t pairs = 0;
    const size_t hot_cap = burst ? kMaxHot : size_t(cfg_.online_hot);
    const int cg_cap = burst ? 14 : int(cfg_.online_cg);
    const size_t pair_cap = burst ? 6000u : size_t(cfg_.max_pairs);
    const uint32_t rounds = burst ? cfg_.young_rounds : cfg_.max_rounds;
    for (uint32_t r = 0; r < rounds; ++r) {
      double g2 = 0;
      const double skip_thr = r == 0 ? 1e-10 : std::max(1e-10, double(cfg_.round_tol) * cfg_.round_tol * first / double(std::max(1u, m)));
      for (uint32_t q = 0; q < m; ++q) {
        g2 += step(todo[q], hot_cap, cg_cap, skip_thr);
        pairs += std::min<size_t>(lists_[todo[q]].size(), hot_cap);
      }
      if (r == 0) first = g2;
      if ((r > 0 && g2 <= double(cfg_.round_tol) * cfg_.round_tol * first) || pairs > pair_cap) break;
    }
    for (uint32_t q = 0; q < m; ++q) quantize(todo[q]);
    ++updates_;
  }

  uint32_t next_stamp() {
    if (++stamp_gen_ == 0) {
      std::fill(cls_stamp_.begin(), cls_stamp_.end(), 0);
      std::fill(ex_stamp_.begin(), ex_stamp_.end(), 0);
      stamp_gen_ = 1;
    }
    return stamp_gen_;
  }

  void quantize(uint32_t c) {
    const float* w = row(W_, c);
    int8_t* dst = &q8_[size_t(c) * dim_];
    qscale_[c] = quantize_i8(w, dim_, dst);
    qsum128_[c] = row_sum128_i8(dst, dim_);
    qbias_[c] = w[dim_];
  }
  void quantize_proto(uint32_t c) {
    int8_t* dst = &pq8_[size_t(c) * dim_];
    if (!active_[c] || shots_[c] == 0) {
      std::fill_n(dst, dim_, int8_t(0));
      pqscale_[c] = 0.f;
      pqsum128_[c] = 0;
      return;
    }
    const double* ps = row(psum_, c);
    double n2 = 0.0;
    for (uint32_t k = 0; k < dim_; ++k) n2 += ps[k] * ps[k];
    const double inv = n2 > 1e-12 ? 1.0 / std::sqrt(n2) : 0.0;
    alignas(32) float mu[kMaxDim];
    for (uint32_t k = 0; k < dim_; ++k) mu[k] = float(ps[k] * inv);
    pqscale_[c] = quantize_i8(mu, dim_, dst);
    pqsum128_[c] = row_sum128_i8(dst, dim_);
  }

  Config cfg_;
  uint32_t dim_, d_, stride_;
  // per class
  std::vector<float> W_, Wref_, W0_, F_, P_, u_, u0_, T_, step_;
  std::vector<double> psum_;
  float PT_ = 0.f;
  std::vector<std::vector<Entry>> lists_;
  std::vector<uint32_t> shots_, cls_stamp_;
  std::vector<uint8_t> active_, unsolved_;
  std::vector<int8_t> q8_, pq8_, r8_;  // int8 rows of W_, unit prototypes, and Wref_
  std::vector<int32_t> qsum128_, pqsum128_, rsum128_;
  std::vector<float> qscale_, pqscale_, qbias_, rscale_;
  uint32_t n_active_ = 0, rotate_ = 0, updates_ = 0, stamp_gen_ = 0;
  float boost_ = 1.f;
  double loss_ = 0;  // -sum log p(label) at the last refresh(true)
  Renewal renewal_;
  // per example
  std::vector<float> Z_, radius_, anchor_, tail_, zstep_;
  std::vector<int8_t> zq_;
  std::vector<double> sum_, sum_ref_;
  std::vector<uint16_t> label_, near_;
  std::vector<uint8_t> live_, near_n_;
  std::vector<uint64_t> id_;
  std::vector<uint32_t> free_, ex_stamp_;
  std::unordered_map<uint64_t, uint32_t> slot_of_;
  uint64_t next_id_ = 0;
  // scratch
  std::vector<float> logit_, ref_logit_, far_, prob_, delta_, batch_mat_;
  std::vector<double> rest_;
  std::vector<uint16_t> order_;
  std::vector<std::pair<float, uint32_t>> hot_, cand_;
  std::vector<float> g_ = std::vector<float>(stride_, 0.f), dir_ = g_, res_ = g_, p_ = g_, hp_ = g_, far_g_ = g_;
};

}  // namespace spinarc
