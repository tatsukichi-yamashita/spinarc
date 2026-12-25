// Spinarc v1.0 tables: base builder, transactional tenant-delta compiler, artifact loading, text encoder.
//
// A tenant delta never copies the base index. It ships a remap (one uint16 per base bucket) plus only the buckets that
// changed. Base and tenant files stay wherever they were mapped or loaded; see TableView for why adjacency is not needed.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include "kernel.hpp"
#include "scanner.hpp"

#if !defined(SPN_NO_MMAP) && (defined(__unix__) || defined(__APPLE__)) && !defined(__wasm__)
#define SPN_HAVE_MMAP 1
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace spinarc {

// ---- artifact memory -----------------------------------------------------------------------------------------------

/// Read-only bytes of an artifact: a shared file mapping where available, otherwise a 64-byte aligned private buffer.
/// Empty (false) if there are no bytes, whatever the reason: no such file, an empty file, no memory, or a size of 0.
class Blob {
 public:
  Blob() = default;
  Blob(Blob&& o) noexcept { *this = std::move(o); }
  Blob& operator=(Blob&& o) noexcept {
    if (this != &o) {
      reset();
      std::swap(data_, o.data_);
      std::swap(size_, o.size_);
      std::swap(mapped_, o.mapped_);
      std::swap(raw_, o.raw_);
    }
    return *this;
  }
  Blob(const Blob&) = delete;
  Blob& operator=(const Blob&) = delete;
  ~Blob() { reset(); }

  static Blob copy_of(const void* p, size_t n) {
    Blob b;
    if (p && b.allocate(n)) std::memcpy(b.raw_, p, n);
    return b;
  }
  /// Maps the file, or reads it when mapping is unavailable (Windows and WASM builds use the read path).
  static Blob open(const char* path) {
    Blob b;
    if (!path) return b;
#if defined(SPN_HAVE_MMAP)
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return b;
    struct stat st;
    if (::fstat(fd, &st) == 0 && st.st_size > 0) {
      void* p = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED) {
        b.data_ = static_cast<const uint8_t*>(p);
        b.size_ = size_t(st.st_size);
        b.mapped_ = true;
      }
    }
    ::close(fd);
#else
    if (std::FILE* f = std::fopen(path, "rb")) {
      if (std::fseek(f, 0, SEEK_END) == 0) {
        const long n = std::ftell(f);
        std::rewind(f);
        if (n > 0 && b.allocate(size_t(n)) && std::fread(b.raw_, 1, size_t(n), f) != size_t(n)) b.reset();
      }
      std::fclose(f);
    }
#endif
    return b;
  }

  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  explicit operator bool() const noexcept { return data_ != nullptr; }

 private:
  bool allocate(size_t n) {
    constexpr size_t kExtra = kAlign + sizeof(void*);
    if (n == 0 || n > size_t(PTRDIFF_MAX) - kExtra) return false;  // no object can be larger, and the sum cannot wrap
    void* p = std::malloc(n + kExtra);
    if (!p) return false;
    const uintptr_t a = (reinterpret_cast<uintptr_t>(p) + sizeof(void*) + kAlign - 1) / kAlign * kAlign;
    std::memcpy(reinterpret_cast<uint8_t*>(a) - sizeof(void*), &p, sizeof p);
    raw_ = reinterpret_cast<uint8_t*>(a);
    data_ = raw_;
    size_ = n;
    return true;
  }
  void heap_free() noexcept {
    if (!raw_) return;
    void* p;
    std::memcpy(&p, raw_ - sizeof(void*), sizeof p);
    std::free(p);
    raw_ = nullptr;
  }
  void reset() noexcept {
#if defined(SPN_HAVE_MMAP)
    if (mapped_) ::munmap(const_cast<uint8_t*>(data_), size_);
#endif
    heap_free();
    data_ = nullptr;
    size_ = 0;
    mapped_ = false;
  }
  const uint8_t* data_ = nullptr;
  uint8_t* raw_ = nullptr;
  size_t size_ = 0;
  bool mapped_ = false;
};

// ---- builders (offline; these allocate) ----------------------------------------------------------------------------

/// Quantises one float row to int4 values and a weight in 1..127, in units of `unit`.
inline uint32_t quantize_row(const float* x, uint32_t dim, float unit, uint8_t* packed) noexcept {
  float mx = 0.f;
  for (uint32_t j = 0; j < dim; ++j) mx = std::max(mx, std::fabs(x[j]));
  const int w = std::min(127, std::max(1, int(std::lround(mx / (7.f * unit)))));
  int8_t q[kMaxDim];
  const float inv = 1.f / (unit * float(w));
  for (uint32_t j = 0; j < dim; ++j) q[j] = int8_t(std::min(7L, std::max(-8L, std::lround(x[j] * inv))));
  pack_row(q, dim, packed);
  return uint32_t(w);
}

namespace detail {

/// Mutable index used while building. Knows the full 64-bit hash of every entry, so entries can be moved.
/// `insert` either succeeds or leaves the index exactly as it was: a failed cuckoo walk must never drop another key.
class IndexBuilder {
 public:
  IndexBuilder(uint32_t n_buckets, uint32_t max_kicks) : b_(n_buckets), h_(size_t(n_buckets) * kSlots, 0), max_kicks_(max_kicks) {}

  /// Adopts an existing index. Fails if a listed key cannot be found, i.e. the KEYS section does not belong to it.
  bool adopt(const Bucket10* index, const uint64_t* hashes, size_t n) {
    std::copy(index, index + b_.size(), b_.begin());
    for (size_t i = 0; i < n; ++i) {
      uint32_t b, s;
      if (!find(hashes[i], &b, &s) || h_[size_t(b) * kSlots + s] != 0) return false;
      h_[size_t(b) * kSlots + s] = hashes[i];
    }
    return true;
  }

  Status insert(uint64_t h, uint32_t row, uint32_t weight, bool* replaced = nullptr) {
    const uint32_t mask = uint32_t(b_.size()) - 1, b1 = bucket1(h, mask), b2 = bucket2(h, mask);
    uint32_t b, s;
    if (find(h, &b, &s)) {  // same tag: the same key, or two keys that the runtime could not tell apart
      if (h_[size_t(b) * kSlots + s] != h) return Status::kTagAlias;
      journal(b);
      set_entry(b_[b], s, h, row, weight, b != b1);
      if (replaced) *replaced = true;
      return Status::kOk;
    }
    if (replaced) *replaced = false;
    // A key in its first bucket is found before one with the same tag in its second bucket, so check both ways.
    if (alias_in(b1, h) || alias_in(b2, h)) return Status::kTagAlias;
    const size_t mark = undo_.size();
    if (place(b1, h, row, weight, false)) return Status::kOk;
    journal(b1);
    b_[b1].spill |= spill_bit(h);
    if (place(b2, h, row, weight, true)) return Status::kOk;
    uint64_t ch = h;
    uint32_t cr = row, cw = weight, cb = b2;
    for (uint32_t kick = 0; kick < max_kicks_; ++kick) {
      const uint32_t v = rng_() % kSlots;
      const uint64_t eh = h_[size_t(cb) * kSlots + v];
      const uint32_t er = entry_row(b_[cb], v), ew = entry_weight(b_[cb], v), e1 = bucket1(eh, mask), e2 = bucket2(eh, mask);
      journal(cb);
      set_entry(b_[cb], v, ch, cr, cw, cb != bucket1(ch, mask));
      h_[size_t(cb) * kSlots + v] = ch;
      const uint32_t alt = cb == e1 ? e2 : e1;
      if (alt == e2) {
        journal(e1);
        b_[e1].spill |= spill_bit(eh);
      }
      ++kicks_;
      if (place(alt, eh, er, ew, alt == e2)) return Status::kOk;
      ch = eh; cr = er; cw = ew; cb = alt;
    }
    rollback(mark);
    return Status::kIndexFull;
  }

  /// True if every stored entry is found under its own hash. Run once after building: later moves can still create an
  /// alias that `insert` could not see (about one build in a million).
  bool verify() const {
    for (size_t i = 0; i < h_.size(); ++i) {
      uint32_t b, s;
      if (h_[i] != 0 && (!find(h_[i], &b, &s) || size_t(b) * kSlots + s != i)) return false;
    }
    return true;
  }
  const std::vector<Bucket10>& buckets() const { return b_; }
  size_t kicks() const { return kicks_; }
  /// Keeps the changes made so far; `rollback_all` can no longer undo them.
  void commit() { undo_.clear(); }

 private:
  struct Undo { uint32_t b; Bucket10 old; uint64_t h[kSlots]; };

  bool find(uint64_t h, uint32_t* b, uint32_t* s) const {
    const uint32_t mask = uint32_t(b_.size()) - 1;
    const uint32_t b1 = bucket1(h, mask), b2 = bucket2(h, mask);
    int slot = match_bucket(b_[b1], tag_low(h), tag_high(h));
    *b = b1;
    if (slot < 0) {
      slot = match_bucket(b_[b2], tag_low(h), uint8_t(tag_high(h) | 1u));
      *b = b2;
    }
    *s = uint32_t(slot);
    return slot >= 0;
  }
  /// True if `h` could later collide after a move: another key in `b` with the same tag bits, whatever its choice flag.
  bool alias_in(uint32_t b, uint64_t h) const {
    for (uint32_t s = 0; s < kSlots; ++s)
      if (b_[b].tag_lo[s] == tag_low(h) && (b_[b].tag_hi[s] | 1u) == (tag_high(h) | 1u)) {
        const uint64_t o = h_[size_t(b) * kSlots + s];
        const uint32_t mask = uint32_t(b_.size()) - 1;
        if (bucket1(o, mask) == bucket1(h, mask) || bucket2(o, mask) == bucket2(h, mask)) return true;
      }
    return false;
  }
  bool place(uint32_t b, uint64_t h, uint32_t row, uint32_t weight, bool second) {
    for (uint32_t s = 0; s < kSlots; ++s)
      if (b_[b].tag_lo[s] == 0) {
        journal(b);
        set_entry(b_[b], s, h, row, weight, second);
        h_[size_t(b) * kSlots + s] = h;
        return true;
      }
    return false;
  }
  void journal(uint32_t b) {
    Undo u;
    u.b = b;
    u.old = b_[b];
    std::copy_n(&h_[size_t(b) * kSlots], kSlots, u.h);
    undo_.push_back(u);
  }
  void rollback(size_t mark) {
    while (undo_.size() > mark) {
      const Undo& u = undo_.back();
      b_[u.b] = u.old;
      std::copy_n(u.h, kSlots, &h_[size_t(u.b) * kSlots]);
      undo_.pop_back();
    }
  }

  std::vector<Bucket10> b_;
  std::vector<uint64_t> h_;
  std::vector<Undo> undo_;
  std::minstd_rand rng_{12345};
  uint32_t max_kicks_;
  size_t kicks_ = 0;
};

}  // namespace detail

struct BaseSpec {
  uint32_t dim = 256;
  float max_load = 0.75f;
  float unit_quantile = 0.9995f;  // rows above this max-abs quantile are clipped when fixed_unit <= 0
  float fixed_unit = 0.f;         // > 0: preserve an explicit pre-polished quantization lattice unit
  bool with_keys = true;
};

/// Builds a base image from unique feature keys and their float rows (row-major, keys.size() * dim) and the output mean.
/// `mean` must be measured with the quantised rows; pass the float mean first, then call again if it moves.
inline Status build_base(const BaseSpec& spec, const std::vector<uint64_t>& keys, const std::vector<float>& rows,
                         const std::vector<float>& mean, std::vector<uint8_t>* image) {
  const size_t n = keys.size();
  if (!detail::row_stride_ok(spec.dim) || n == 0 || n > kMaxRows || rows.size() != n * spec.dim || mean.size() != spec.dim) return Status::kInvalidArgument;
  uint32_t nb = 2;
  while (double(nb) * kSlots * double(spec.max_load) < double(n)) nb *= 2;
  if (nb > kMaxBuckets) return Status::kCapacity;
  std::vector<float> mx(n, 0.f);
  for (size_t i = 0; i < n; ++i)
    for (uint32_t j = 0; j < spec.dim; ++j) mx[i] = std::max(mx[i], std::fabs(rows[i * spec.dim + j]));
  std::vector<float> sorted = mx;
  std::sort(sorted.begin(), sorted.end());
  const float unit = spec.fixed_unit > 0.f ? spec.fixed_unit : std::max(1e-12f, sorted[size_t(double(spec.unit_quantile) * double(n - 1))] / (7.f * 127.f));
  std::vector<uint8_t> packed(n * spec.dim / 2);
  std::vector<uint32_t> weight(n);
  for (size_t i = 0; i < n; ++i) weight[i] = quantize_row(&rows[i * spec.dim], spec.dim, unit, &packed[i * spec.dim / 2]);

  for (uint32_t attempt = 0; attempt < 64; ++attempt) {  // a new seed on the rare alias or failed placement
    const uint64_t seed = attempt ? finish(attempt * 0x9E3779B97F4A7C15ull) : 0;
    detail::IndexBuilder ix(nb, 512);
    Status st = Status::kOk;
    for (size_t i = 0; i < n && st == Status::kOk; ++i) {
      bool replaced = false;
      st = ix.insert(reseed(keys[i], seed), uint32_t(i), weight[i], &replaced);
      if (replaced) return Status::kDuplicate;
      ix.commit();
    }
    if (st != Status::kOk || !ix.verify()) continue;
    FileHeader h{};
    h.kind = kKindBase;
    h.hash_seed = seed;
    h.dim = spec.dim;
    h.n_rows = uint32_t(n);
    h.n_buckets = nb;
    h.scanner_id = kScannerId;
    h.unit = unit;
    detail::ImageWriter w;
    w.add(kSecIndex, sizeof(Bucket10), ix.buckets().data(), size_t(nb) * sizeof(Bucket10));
    w.add(kSecRows, spec.dim / 2, packed.data(), packed.size());
    w.add(kSecMean, sizeof(float), mean.data(), mean.size() * sizeof(float));
    if (spec.with_keys) w.add(kSecKeys, sizeof(uint64_t), keys.data(), n * sizeof(uint64_t));
    *image = w.finish(h);
    return Status::kOk;
  }
  return Status::kIndexFull;
}

struct DeltaReport {
  uint32_t replaced = 0, inserted = 0, aliased = 0, dirty_buckets = 0;
  size_t kicks = 0;
};

/// Compiles a tenant delta: each key either replaces the base row of the same key or is new.
/// A key whose tag cannot be told apart from another key's is skipped and counted in `aliased`: the other key keeps its row,
/// and looking up the skipped one usually finds that row, like any false hit of an unknown key.
/// If the index is full, nothing is produced: a delta must never make a base key unreachable.
/// `mean` (dim floats) replaces the output mean of the base; pass null to keep it.
inline Status compile_delta(const BaseTable& base, const std::vector<uint64_t>& keys, const std::vector<float>& rows,
                            const float* mean, std::vector<uint8_t>* image, DeltaReport* report = nullptr) {
  const FileHeader* bh = base.header;
  const uint32_t dim = bh->dim, nb = bh->n_buckets;
  if (!base.keys) return Status::kUnsupported;
  if (rows.size() != keys.size() * dim) return Status::kInvalidArgument;
  if (keys.size() > kMaxRows - bh->n_rows) return Status::kCapacity;
  detail::IndexBuilder ix(nb, 512);
  std::vector<uint64_t> hashes(bh->n_rows);
  for (uint32_t i = 0; i < bh->n_rows; ++i) hashes[i] = reseed(base.keys[i], bh->hash_seed);
  if (!ix.adopt(base.index, hashes.data(), hashes.size())) return Status::kCorrupt;
  std::unordered_map<uint64_t, uint32_t> seen;
  std::vector<uint8_t> packed(keys.size() * dim / 2);
  DeltaReport rep;
  for (size_t i = 0; i < keys.size(); ++i) {
    if (!seen.emplace(keys[i], uint32_t(i)).second) return Status::kDuplicate;
    const uint32_t w = quantize_row(&rows[i * dim], dim, bh->unit, &packed[i * dim / 2]);
    bool replaced = false;
    const Status st = ix.insert(reseed(keys[i], bh->hash_seed), bh->n_rows + uint32_t(i), w, &replaced);
    if (st == Status::kTagAlias) { ++rep.aliased; continue; }
    if (st != Status::kOk) return st;
    ++(replaced ? rep.replaced : rep.inserted);
    ix.commit();
  }
  if (!ix.verify()) return Status::kTagAlias;
  std::vector<uint16_t> remap(nb);
  std::vector<Bucket10> dirty;
  for (uint32_t b = 0; b < nb; ++b) {
    if (std::memcmp(&ix.buckets()[b], &base.index[b], sizeof(Bucket10)) == 0) { remap[b] = uint16_t(b); continue; }
    remap[b] = uint16_t(kRemapTenant | dirty.size());
    dirty.push_back(ix.buckets()[b]);
  }
  rep.dirty_buckets = uint32_t(dirty.size());
  rep.kicks = ix.kicks();
  FileHeader h = *bh;
  h.kind = kKindDelta;
  h.base_digest = bh->content_digest;
  h.n_rows = uint32_t(keys.size());
  detail::ImageWriter w;
  w.add(kSecRemap, sizeof(uint16_t), remap.data(), remap.size() * sizeof(uint16_t));
  w.add(kSecDirty, sizeof(Bucket10), dirty.data(), dirty.size() * sizeof(Bucket10));
  w.add(kSecDeltaRows, dim / 2, packed.data(), packed.size());
  if (mean) w.add(kSecMean, sizeof(float), mean, dim * sizeof(float));
  *image = w.finish(h);
  if (report) *report = rep;
  return Status::kOk;
}

// ---- encoder -------------------------------------------------------------------------------------------------------

struct Encoding {
  alignas(32) float z[kMaxDim];  // unit vector
  float radius = 0.f;            // length before normalisation: the confidence of the table itself
  uint32_t features = 0, hits = 0;
  bool truncated = false;        // text beyond the feature limit was ignored
};

/// Computes per-feature Q6 causal survival weights `mult_q6[0..n)` (`1..64`, where `64 = 1.0`) in reverse reading order.
/// Returns the net Q16 survival across the batch (`65536 = 1.0`) for multi-batch streaming carry.
/// `initial_right_content` is 0 on the final batch and >= 2 on non-final batches (since future tokens follow).
inline uint32_t compute_causal_mult_q6(const uint16_t* decay_after_q8, const uint8_t* content_after,
                                       size_t n, uint32_t initial_right_content, uint8_t* mult_q6) noexcept {
  uint32_t surv_q16 = 65536u;
  uint32_t right_content = initial_right_content;
  for (size_t i = n; i-- > 0;) {
    const uint16_t d = decay_after_q8[i];
    if (d < kDecayNoneQ8) {
      if (right_content >= 2) {
        surv_q16 = (surv_q16 * uint32_t(d) + 128u) >> 8;
      } else if (right_content == 1) {
        // At least 1 content token follows: apply gentle token step decay (never harsh trailing punctuation/pivot drops)
        const uint32_t dg = std::max<uint32_t>(uint32_t(d), uint32_t(kDecayTokenQ8));
        surv_q16 = (surv_q16 * dg + 128u) >> 8;
      }
    }
    mult_q6[i] = uint8_t(std::min<uint32_t>(64u, std::max<uint32_t>(1u, (surv_q16 + 512u) >> 10)));
    right_content += content_after[i];
  }
  return surv_q16;
}

/// All memory one thread needs for encoding and routing (about 64 KB). Reuse it; never share it between threads.
struct Scratch {
  static constexpr size_t kBatch = 2048;
  alignas(64) int32_t acc[kMaxDim];
  alignas(64) int32_t batch_acc[kMaxDim];
  uint64_t keys[kBatch];
  uint16_t decay_after_q8[kBatch];
  uint8_t content_after[kBatch];
  uint8_t mult_q6[kBatch];
  Hit hits[kBatch];
  Scanner scanner;
};

/// Encodes a text with exact integer Causal Exponential-Decay Pooling (100% bit-identical across Scalar/AVX2/AVX-512/NEON/WASM).
inline void encode(const TableView& t, const char* text, size_t len, Scratch& s, Encoding* out) noexcept {
  constexpr uint32_t kMaxFeatures = 1u << 20;
  std::memset(s.acc, 0, t.dim * sizeof(int32_t));
  size_t n = 0, hits = 0, features = 0;
  uint64_t mass_q12 = 0;
  bool truncated = false, has_prior_batch = false;

  auto flush = [&](bool is_final_batch) {
    if (n == 0) return;
    const uint32_t net_surv_q16 = compute_causal_mult_q6(
        s.decay_after_q8, s.content_after, n, is_final_batch ? 0u : 2u, s.mult_q6);
    const size_t k = lookup_causal(t, s.keys, s.mult_q6, n, s.hits, &hits, &mass_q12);
    if (!has_prior_batch) {
      const int64_t batch_w = accumulate(s.hits, k, t.row_bytes, s.acc);
      const int32_t bias = int32_t(8 * batch_w);
      for (uint32_t j = 0; j < t.dim; ++j) s.acc[j] -= bias;
    } else {
      if (net_surv_q16 < 65536u) {
        for (uint32_t j = 0; j < t.dim; ++j)
          s.acc[j] = int32_t((int64_t(s.acc[j]) * int64_t(net_surv_q16) + 32768) >> 16);
        const uint64_t sq_q16 = (uint64_t(net_surv_q16) * uint64_t(net_surv_q16) + 32768u) >> 16;
        mass_q12 = (mass_q12 * sq_q16 + 32768u) >> 16;
      }
      std::memset(s.batch_acc, 0, t.dim * sizeof(int32_t));
      const int64_t batch_w = accumulate(s.hits, k, t.row_bytes, s.batch_acc);
      const int32_t bias = int32_t(8 * batch_w);
      for (uint32_t j = 0; j < t.dim; ++j) s.acc[j] += s.batch_acc[j] - bias;
    }
    has_prior_batch = true;
    n = 0;
  };

  s.scanner.run_causal(
      text, len,
      [&](uint64_t key) {
        if (features == kMaxFeatures) { truncated = true; return; }
        if (n == Scratch::kBatch) flush(false);
        ++features;
        s.keys[n] = key;
        s.decay_after_q8[n] = kDecayNoneQ8;
        s.content_after[n] = 0;
        ++n;
      },
      [&](uint16_t d_q8, bool is_content) {
        if (n == 0 || truncated) return;
        if (d_q8 < kDecayNoneQ8) {
          s.decay_after_q8[n - 1] = uint16_t((uint32_t(s.decay_after_q8[n - 1]) * uint32_t(d_q8) + 128u) >> 8);
        }
        if (is_content && s.content_after[n - 1] < 255u) ++s.content_after[n - 1];
      });
  flush(true);

  const float eff_hits = float(double(mass_q12) * (1.0 / 4096.0));
  const float scale = (hits && eff_hits > 1e-9f) ? t.unit / std::sqrt(eff_hits) : 0.f;
  float nn = 0.f;
  float part[8] = {0.f};
  for (uint32_t j = 0; j < t.dim; j += 8)
    for (uint32_t k = 0; k < 8; ++k) {
      const float x = scale * float(s.acc[j + k]) - t.mean[j + k];
      out->z[j + k] = x;
      part[k] += x * x;
    }
  for (float p : part) nn += p;
  out->radius = std::sqrt(nn);
  const float inv = 1.f / std::max(out->radius, 1e-12f);
  for (uint32_t j = 0; j < t.dim; ++j) out->z[j] *= inv;
  out->features = uint32_t(features);
  out->hits = uint32_t(hits);
  out->truncated = truncated;
}

}  // namespace spinarc
