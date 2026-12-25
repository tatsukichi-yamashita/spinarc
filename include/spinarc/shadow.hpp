// Spinarc v1.0 Cross-Space Shadow Residualization (optional zero-label orthogonal auxiliary & lexical fusion).
//
// Zero-overhead design:
//   - Disabled by default (Published::shadow == nullptr -> 0 bytes per route, single null-pointer check on hot path).
//   - Touches zero bytes of the .spnx / .spnd binary formats and zero lines of kernel.hpp, live_head.hpp, or gate.hpp.
//   - Allocates zero heap memory during route(), route_batch(), rank(), and route_clauses() via ShadowScratch.
//
// Two zero-label orthogonal channels:
//   1. LexicalShadow: Sparse causal word+pair Okapi BM25 / rare-IDF voter minus its primary Nadaraya-Watson anchor
//      shadow q_hat^B = sum_{m in N_k(z^A)} p_m^A(z^A) P*_m, gated by observed rare-IDF mass m / (m + kappa).
//      Eliminates common-word double-counting on paraphrases (exact 0 perturbation when rare match mass == 0) while
//      recovering exact API identifiers, error codes, and model numbers on 0/1-shot schemas.
//   2. TableShadow: Bias-corrected cross-space innovation between the primary .spnx view A and a secondary .spnx
//      view B over unlabeled anchors U, gated by manifold coherence rho_B = min(1, ||z_tilde^B||^2 / ||z_hat^A||^2).
//      Guarantees finite-anchor collinear cancellation (B = Q A -> 0 perturbation) and automatic noise abstention.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include "gate.hpp"

namespace spinarc {

constexpr uint32_t kMaxShadowAnchors = 4096;
constexpr uint32_t kMaxShadowTopK = 128;

struct LexicalShadowOptions {
  float lambda = 0.35f;          // positive residual gain scale (internal boost = 8 * lambda * gate * max(0, cos_act - cos_hat))
  float beta = 16.f;             // primary anchor softmax inverse temperature
  uint32_t top_k = 64;           // sparse top-k anchor neighborhood size (1..kMaxShadowTopK)
  float kappa = 2.0f;            // rare-IDF mass gate half-saturation: gate = mass / (mass + kappa)
  float max_rare_df = 0.025f;    // max class-DF share for in-table tokens (<= max(1, K/40)); OOV tokens always eligible up to K/8
  float in_table_weight = 0.25f; // conservative weight for in-table tokens already known to .spnx (OOV tokens get 1.0)
  float k1 = 1.5f;               // Okapi BM25 term-frequency saturation
  float b = 0.75f;               // Okapi BM25 document-length normalization
  uint32_t max_anchors = 1024;   // cap on stored primary anchor vectors (<= kMaxShadowAnchors)
};

struct TableShadowOptions {
  float lambda = 0.50f;        // cross-view innovation weight relative to primary query logit dispersion
  float beta = 16.f;           // anchor softmax inverse temperature
  uint32_t top_k = 64;         // sparse top-k anchor neighborhood size (1..kMaxShadowTopK)
  uint32_t max_anchors = 1024; // cap on stored anchor pairs (<= kMaxShadowAnchors)
};

/// Pre-allocated per-thread scratch buffers for zero-heap Shadow Residual evaluation.
struct ShadowScratch {
  static constexpr size_t kMaxQueryTerms = 512;
  Scanner scanner;
  Scratch sec_encoder;
  Encoding sec_z;
  uint32_t cp_buf[Scanner::kWindow + 1];
  uint64_t q_keys[kMaxQueryTerms];
  uint16_t q_dec[kMaxQueryTerms];
  uint8_t q_cnt[kMaxQueryTerms];
  uint8_t q_mq[kMaxQueryTerms];
  uint8_t q_is_code[kMaxQueryTerms];
  uint32_t dedup_slot[kMaxQueryTerms];
  float dedup_w[kMaxQueryTerms];
  alignas(32) int32_t anc_dot[kMaxShadowAnchors];
  alignas(32) float anc_scores[kMaxShadowAnchors];
  uint16_t top_idx[kMaxShadowTopK];
  float top_val[kMaxShadowTopK];
  alignas(32) float v_act[kMaxClasses];
  alignas(32) float v_hat[kMaxClasses];
  alignas(32) float s_a[kMaxClasses];
  alignas(32) float s_b[kMaxClasses];
  alignas(32) float sh_a[kMaxClasses];
  alignas(32) float sh_b[kMaxClasses];
  alignas(32) float z_hat_a[kMaxDim];
  alignas(32) float z_hat_b[kMaxDim];
  alignas(32) float z_self_b[kMaxDim];
};

namespace detail {

/// Extracts causal-weighted content words & compound alphanumeric/underscore/hyphen identifiers (e.g. E_7042, pod_group_x042),
/// excluding pure standalone numeric arguments, stopwords, and punctuation marks. Also writes `*out_content_tokens`.
inline size_t extract_causal_word_pairs(const char* text, size_t len, ShadowScratch& s,
                                        size_t* out_content_tokens = nullptr) noexcept {
  constexpr uint64_t kLexWordSeed = 0x30D5ull;  // matches Scanner::kWord for exact .spnx vocabulary lookup
  const size_t n = s.scanner.normalize(text, len, s.cp_buf);
  const uint32_t* cp = s.cp_buf;
  bool has_kana = false;
  for (size_t i = 0; i < n; ++i) {
    const Script sc0 = script_of(cp[i]);
    if (sc0 == kHiragana || sc0 == kKatakana) { has_kana = true; break; }
  }
  size_t m = 0, n_content = 0;
  uint64_t prev_latin = 0;

  const auto push_key = [&](uint64_t h, uint8_t is_code = 0) noexcept {
    if (m >= ShadowScratch::kMaxQueryTerms) return;
    s.q_keys[m] = h ? h : 1ull;
    s.q_dec[m] = kDecayNoneQ8;
    s.q_cnt[m] = 0;
    s.q_is_code[m] = is_code;
    ++m;
  };
  const auto push_step = [&](uint16_t d_q8, bool is_content) noexcept {
    if (is_content) ++n_content;
    if (m == 0) return;
    if (d_q8 < kDecayNoneQ8)
      s.q_dec[m - 1] = uint16_t((uint32_t(s.q_dec[m - 1]) * uint32_t(d_q8) + 128u) >> 8);
    if (is_content && s.q_cnt[m - 1] < 255u) ++s.q_cnt[m - 1];
  };
  const auto is_alnum_ascii_or_lat = [&](uint32_t c) noexcept {
    const auto cl = classify(c);
    return cl == kDigit || (cl == kLetter && script_of(c) == kLatin);
  };
  const auto is_id_joiner = [&](size_t idx) noexcept {
    const uint32_t c = cp[idx];
    if (c == '_') return idx + 1 < n && is_alnum_ascii_or_lat(cp[idx + 1]);
    if (c == '-') {
      return idx > 0 && idx + 1 < n && is_alnum_ascii_or_lat(cp[idx + 1]) &&
             (classify(cp[idx - 1]) == kDigit || classify(cp[idx + 1]) == kDigit);
    }
    return false;
  };

  size_t p = 0;
  while (p < n) {
    if (cp[p] == '\n') {
      prev_latin = 0;
      push_step(kDecaySentenceQ8, false);
      ++p;
      continue;
    }
    const auto cl = classify(cp[p]);
    if (cl == kSpace) { ++p; continue; }

    if (is_alnum_ascii_or_lat(cp[p])) {
      size_t q = p + 1;
      while (q < n && (is_alnum_ascii_or_lat(cp[q]) || is_id_joiner(q))) ++q;
      bool has_letter = false, has_non_letter = false;
      for (size_t k = p; k < q; ++k) {
        if (classify(cp[k]) == kLetter) has_letter = true;
        else has_non_letter = true;
      }
      if (!has_letter) {
        // Pure standalone number (argument value, not an identifier)
        prev_latin = 0;
        push_step(kDecayTokenQ8, true);
      } else if (!has_non_letter) {
        const uint64_t lw = pack_ascii10(cp + p, q - p);
        if (lw == lit_ascii10("actually") || lw == lit_ascii10("nevermind") ||
            (prev_latin == lit_ascii10("never") && lw == lit_ascii10("mind")) ||
            (prev_latin == lit_ascii10("wait") && lw == lit_ascii10("no")) ||
            (prev_latin == lit_ascii10("scratch") && lw == lit_ascii10("that")) ||
            (prev_latin == lit_ascii10("forget") && lw == lit_ascii10("that"))) {
          push_step(kDecayRetractQ8, false);
        } else if (non_content_latin(lw)) {
          push_step(kDecayTokenQ8, false);
        } else {
          uint64_t w = kLexWordSeed;
          for (size_t k = p; k < q; ++k) w = mix(w, cp[k]);
          push_key(finish(w));
          push_step(kDecayTokenQ8, true);
        }
        prev_latin = lw;
      } else {
        // Compound identifier with letters + digits/underscore/hyphen (e.g. e_7042, pod_group_x042, zqx9941_alpha)
        prev_latin = 0;
        uint64_t w = 0xC0DE1D5EED0030D5ull;
        for (size_t k = p; k < q; ++k) w = mix(w, cp[k]);
        push_key(finish(w), 1u);
        push_step(kDecayTokenQ8, true);
      }
      p = q;
      continue;
    }

    if (cl == kLetter) {
      size_t q = p + 1;
      while (q < n && cp[q] != '\n' && classify(cp[q]) == kLetter && script_of(cp[q]) != kLatin) ++q;
      size_t a = p;
      while (a < q) {
        const Script sc = script_of(cp[a]);
        size_t b = a + 1;
        while (b < q && script_of(cp[b]) == sc) ++b;
        if (sc == kHan) {
          while (b + 1 < q && script_of(cp[b]) == kHiragana && !ja_case_particle(cp[b]) && script_of(cp[b + 1]) == kHan) {
            b += 2;
            while (b < q && script_of(cp[b]) == kHan) ++b;
          }
        }
        const bool non_c = non_content_ja(cp + a, b - a, sc);
        const bool zh_bigrams = !non_c && !has_kana && sc == kHan && (b - a) >= 3;
        size_t pivot_end = 0;
        for (size_t pos = a; pos < b; ++pos) {
          if (zh_bigrams && pos + 1 < b) {
            push_key(finish(mix(mix(kLexWordSeed, cp[pos]), cp[pos + 1])));
          }
          if (pos >= pivot_end) {
            if (sc == kHiragana) {
              if (const size_t plen = ja_retract_len(cp, pos, b)) pivot_end = pos + plen;
            } else if (sc == kHan) {
              if (const size_t plen = zh_retract_len(cp, pos, b)) pivot_end = pos + plen;
            }
          }
          if (pivot_end && pos + 1 == pivot_end) {
            push_step(kDecayRetractQ8, false);
            pivot_end = 0;
          }
        }
        prev_latin = 0;
        if (!non_c) {
          uint64_t w = kLexWordSeed;
          for (size_t k = a; k < b; ++k) w = mix(w, cp[k]);
          push_key(finish(w));
        }
        push_step(kDecayTokenQ8, !non_c);
        a = b;
      }
      p = q;
      continue;
    }

    const uint16_t md = mark_decay_q8(cp[p]);
    if (md != kDecayNoneQ8) {
      prev_latin = 0;
      push_step(md, false);
    }
    ++p;
  }
  if (m > 0) compute_causal_mult_q6(s.q_dec, s.q_cnt, m, 0u, s.q_mq);
  if (out_content_tokens) *out_content_tokens = n_content;
  return m;
}

/// Computes top-k softmax weights over `scores[0..n_anc)` scaled by `beta` into `top_idx[0..k_eff)` and `top_val[0..k_eff)`.
inline size_t anchor_topk_softmax(const float* scores, size_t n_anc, float beta, uint32_t top_k,
                                  uint16_t* top_idx, float* top_val) noexcept {
  if (n_anc == 0) return 0;
  const size_t k = std::min<size_t>(std::max<size_t>(1, std::min<uint32_t>(top_k, kMaxShadowTopK)), n_anc);
  if (k < n_anc) {
    for (size_t i = 0; i < k; ++i) {
      const float v = scores[i];
      size_t pos = i;
      while (pos > 0 && v > top_val[pos - 1]) {
        top_val[pos] = top_val[pos - 1];
        top_idx[pos] = top_idx[pos - 1];
        --pos;
      }
      top_val[pos] = v;
      top_idx[pos] = uint16_t(i);
    }
    for (size_t i = k; i < n_anc; ++i) {
      const float v = scores[i];
      if (v <= top_val[k - 1]) continue;
      size_t pos = k - 1;
      while (pos > 0 && v > top_val[pos - 1]) {
        top_val[pos] = top_val[pos - 1];
        top_idx[pos] = top_idx[pos - 1];
        --pos;
      }
      top_val[pos] = v;
      top_idx[pos] = uint16_t(i);
    }
  } else {
    float mx = scores[0];
    for (size_t i = 0; i < k; ++i) {
      top_idx[i] = uint16_t(i);
      top_val[i] = scores[i];
      if (scores[i] > mx) mx = scores[i];
    }
    const double sum = exp_all(top_val, k, mx, beta, top_val);
    const float inv = float(1.0 / std::max(sum, 1e-30));
    for (size_t i = 0; i < k; ++i) top_val[i] *= inv;
    return k;
  }
  const float mx = top_val[0];
  const double sum = exp_all(top_val, k, mx, beta, top_val);
  const float inv = float(1.0 / std::max(sum, 1e-30));
  for (size_t i = 0; i < k; ++i) top_val[i] *= inv;
  return k;
}

/// Centers `x[0..k)` in-place and returns its RMS dispersion (>= eps). Divides `x` by that dispersion.
inline float standardize_inplace(float* x, size_t k, float eps = 1e-8f) noexcept {
  if (k == 0) return eps;
  double sum = 0.0;
  for (size_t i = 0; i < k; ++i) sum += double(x[i]);
  const float mean = float(sum / double(k));
  double s2 = 0.0;
  for (size_t i = 0; i < k; ++i) {
    x[i] -= mean;
    s2 += double(x[i]) * double(x[i]);
  }
  const float sd = float(std::max(std::sqrt(s2 / double(k)), double(eps)));
  const float inv = 1.f / sd;
  for (size_t i = 0; i < k; ++i) x[i] *= inv;
  return sd;
}

inline float rms_dispersion(const float* x, size_t k, float floor_sd = 0.25f) noexcept {
  if (k <= 1) return floor_sd;
  double sum = 0.0;
  for (size_t i = 0; i < k; ++i) sum += double(x[i]);
  const double mean = sum / double(k);
  double s2 = 0.0;
  for (size_t i = 0; i < k; ++i) {
    const double d = double(x[i]) - mean;
    s2 += d * d;
  }
  return float(std::max(std::sqrt(s2 / double(k)), double(floor_sd)));
}

inline void center_scale_inplace(float* x, size_t k, float ref_sd) noexcept {
  if (k == 0) return;
  double sum = 0.0;
  for (size_t i = 0; i < k; ++i) sum += double(x[i]);
  const float mean = float(sum / double(k));
  const float inv = 1.f / std::max(ref_sd, 1e-8f);
  for (size_t i = 0; i < k; ++i) x[i] = (x[i] - mean) * inv;
}

}  // namespace detail

/// Immutable RCU snapshot of the sparse lexical shadow residualizer.
struct LexicalShadowSnapshot {
  struct Slot {
    uint64_t key = 0;        // 0 = empty (word/pair tags in bits 62..63 guarantee valid keys != 0)
    float rare_idf = 0.f;
    uint32_t post_off = 0;
    uint32_t post_len = 0;
  };
  struct Posting {
    uint16_t routable_idx = 0;
    uint16_t pad = 0;
    float weight = 0.f;
  };

  LexicalShadowOptions opt;
  uint32_t dim = 0;
  uint32_t n_anchors = 0;
  uint32_t slot_mask = 0;
  std::vector<Slot> table;          // open-addressed power-of-2 rare lexical hash table
  std::vector<Posting> postings;    // inverted BM25 class profile postings
  std::vector<int8_t> anc_q8;       // [n_anchors, dim] quantized primary anchor unit vectors
  std::vector<int32_t> anc_sum128;  // precomputed 128 * row_sum for single-pass VNNI
  std::vector<float> anc_scale;     // quantization step per anchor
  std::vector<uint32_t> anc_ptr;    // CSR row offsets [n_anchors + 1] for P*_{m, c}
  std::vector<uint16_t> anc_cls;    // CSR routable class index
  std::vector<float> anc_val;       // CSR anchor-to-class BM25 score P*_{m, c}

  void apply(const char* text, size_t len, const float* z_primary, size_t k_routable,
             ShadowScratch& s, float* logits, float* inout_max_proto = nullptr) const noexcept {
    if (k_routable <= 1 || table.empty() || n_anchors == 0 || opt.lambda == 0.f) return;
    size_t n_content = 0;
    const size_t n_terms = detail::extract_causal_word_pairs(text, len, s, &n_content);
    if (n_terms == 0) return;

    size_t n_matched = 0;
    for (size_t t = 0; t < n_terms; ++t) {
      const uint64_t key = s.q_keys[t];
      const float wc = float(s.q_mq[t]) * (1.f / 64.f);
      if (wc <= 0.f) continue;
      uint32_t idx = uint32_t((key ^ (key >> 31)) * 0x9e3779b97f4a7c15ull) & slot_mask;
      for (;;) {
        const Slot& sl = table[idx];
        if (sl.key == 0) break;
        if (sl.key == key) {
          bool seen = false;
          for (size_t u = 0; u < n_matched; ++u) {
            if (s.dedup_slot[u] == idx) {
              if (wc > s.dedup_w[u]) s.dedup_w[u] = wc;
              seen = true;
              break;
            }
          }
          if (!seen) {
            s.dedup_slot[n_matched] = idx;
            s.dedup_w[n_matched] = wc;
            ++n_matched;
          }
          break;
        }
        idx = (idx + 1u) & slot_mask;
      }
    }
    if (n_matched == 0) return;

    std::fill_n(s.v_act, k_routable, 0.f);
    float mass = 0.f, q_norm2 = 0.f;
    for (size_t u = 0; u < n_matched; ++u) {
      const Slot& sl = table[s.dedup_slot[u]];
      const float qw = s.dedup_w[u] * sl.rare_idf;
      mass += qw;
      q_norm2 += qw * qw;
      const Posting* p = postings.data() + sl.post_off;
      for (uint32_t j = 0; j < sl.post_len; ++j) {
        if (p[j].routable_idx < k_routable) s.v_act[p[j].routable_idx] += qw * p[j].weight;
      }
    }
    float max_v = 0.f;
    for (size_t i = 0; i < k_routable; ++i)
      if (s.v_act[i] > max_v) max_v = s.v_act[i];
    // Theorem 2 (OOV / Zero-Rare-Overlap Harmlessness): exact zero perturbation in < 1 us.
    if (!(mass > 1e-12f && max_v > 1e-12f)) return;

    // Normalize actual lexical match by full-query L2 norm (accounting for unmatched content words so a 1-word
    // accidental graze inside a long query does not masquerade as a 1.0 full-query match).
    const size_t unmatched_c = n_content > n_matched ? (n_content - n_matched) : 0;
    const float mean_w2 = q_norm2 / float(std::max<size_t>(n_matched, 1));
    const float full_qnorm2 = q_norm2 + 0.35f * float(unmatched_c) * mean_w2;
    const float inv_qn = 1.f / std::sqrt(std::max(full_qnorm2, 1e-12f));
    for (size_t i = 0; i < k_routable; ++i) s.v_act[i] *= inv_qn;
    const float lex_cos = std::min(1.f, max_v * inv_qn);

    const float gate = mass / (mass + std::max(opt.kappa, 1e-6f));
    if (inout_max_proto) {
      *inout_max_proto = std::max(*inout_max_proto, std::sqrt(gate) * lex_cos);
    }

    alignas(32) int8_t q8[kMaxDim];
    const float qstep = quantize_i8(z_primary, dim, q8);
    dot_i8_rows_presum(q8, anc_q8.data(), anc_sum128.data(), n_anchors, dim, s.anc_dot);
    for (uint32_t m = 0; m < n_anchors; ++m)
      s.anc_scores[m] = float(s.anc_dot[m]) * (qstep * anc_scale[m]);

    const size_t k_anc = detail::anchor_topk_softmax(
        s.anc_scores, n_anchors, opt.beta, opt.top_k, s.top_idx, s.top_val);

    std::fill_n(s.v_hat, k_routable, 0.f);
    for (size_t j = 0; j < k_anc; ++j) {
      const uint32_t m = s.top_idx[j];
      const float pm = s.top_val[j];
      for (uint32_t e = anc_ptr[m]; e < anc_ptr[m + 1]; ++e) {
        const uint16_t ci = anc_cls[e];
        if (ci < k_routable) s.v_hat[ci] += pm * anc_val[e];
      }
    }

    // One-sided positive innovation max(0, cos_act - cos_hat): boosts unexpected rare/OOV identifier matches
    // while NEVER penalizing paraphrases where literal support words are absent.
    const float gain = (8.0f * opt.lambda) * gate;
    for (size_t i = 0; i < k_routable; ++i) {
      const float pos_res = std::max(0.f, s.v_act[i] - s.v_hat[i]);
      logits[i] += gain * pos_res;
    }
  }
};

/// Immutable RCU snapshot of the secondary .spnx table cross-space shadow residualizer.
struct TableShadowSnapshot {
  TableShadowOptions opt;
  TableView sec_view;
  std::shared_ptr<const void> sec_pin;
  uint32_t dim_a = 0;
  uint32_t dim_b = 0;
  uint32_t n_anchors = 0;
  std::vector<float> anc_a;    // [n_anchors, dim_a] FP32 unit vectors (preserves exact O(D) isometric invariance)
  std::vector<float> anc_b;    // [n_anchors, dim_b] FP32 unit vectors
  std::vector<float> proto_a;  // [k_routable, dim_a] FP32 unit class prototypes in primary space A
  std::vector<float> proto_b;  // [k_routable, dim_b] FP32 unit class prototypes in secondary space B

  static void matvec_rows(const float* mat, size_t rows, uint32_t dim, const float* vec, float* out) noexcept {
    size_t r = 0;
    for (; r + 4 <= rows; r += 4) {
      dot4_f32(mat + r * dim, mat + (r + 1) * dim, mat + (r + 2) * dim, mat + (r + 3) * dim,
               vec, dim, &out[r], &out[r + 1], &out[r + 2], &out[r + 3]);
    }
    for (; r < rows; ++r) out[r] = dot_f32(mat + r * dim, vec, dim);
  }

  static void weighted_sum_rows(const float* mat, uint32_t dim, const uint16_t* idx, const float* w,
                                size_t k, float* out) noexcept {
    std::fill_n(out, dim, 0.f);
    size_t j = 0;
    for (; j + 4 <= k; j += 4) {
      axpy4_f32(w[j], mat + size_t(idx[j]) * dim,
                w[j + 1], mat + size_t(idx[j + 1]) * dim,
                w[j + 2], mat + size_t(idx[j + 2]) * dim,
                w[j + 3], mat + size_t(idx[j + 3]) * dim,
                out, dim);
    }
    for (; j < k; ++j) axpy_f32(w[j], mat + size_t(idx[j]) * dim, out, dim);
  }

  void apply(const char* text, size_t len, const float* z_primary, size_t k_routable,
             ShadowScratch& s, float* logits) const noexcept {
    if (k_routable <= 1 || !sec_pin || n_anchors == 0 || opt.lambda == 0.f) return;
    if (proto_a.size() != k_routable * dim_a || proto_b.size() != k_routable * dim_b) return;

    encode(sec_view, text, len, s.sec_encoder, &s.sec_z);
    if (s.sec_z.hits == 0) return;

    // 1. Primary anchor neighborhood p^A(q) -> project z_hat^A and cross-shadow z_hat^B
    matvec_rows(anc_a.data(), n_anchors, dim_a, z_primary, s.anc_scores);
    const size_t ka = detail::anchor_topk_softmax(
        s.anc_scores, n_anchors, opt.beta, opt.top_k, s.top_idx, s.top_val);
    weighted_sum_rows(anc_a.data(), dim_a, s.top_idx, s.top_val, ka, s.z_hat_a);
    weighted_sum_rows(anc_b.data(), dim_b, s.top_idx, s.top_val, ka, s.z_hat_b);

    // 2. Secondary self-neighborhood p^B(q) -> z_self^B for manifold coherence gate rho_B
    matvec_rows(anc_b.data(), n_anchors, dim_b, s.sec_z.z, s.anc_scores);
    const size_t kb = detail::anchor_topk_softmax(
        s.anc_scores, n_anchors, opt.beta, opt.top_k, s.top_idx, s.top_val);
    weighted_sum_rows(anc_b.data(), dim_b, s.top_idx, s.top_val, kb, s.z_self_b);

    const float norm_a2 = dot_f32(s.z_hat_a, s.z_hat_a, dim_a);
    const float norm_b2 = dot_f32(s.z_self_b, s.z_self_b, dim_b);
    const float rho_b = std::min(1.f, norm_b2 / std::max(norm_a2, 1e-12f));
    if (rho_b <= 1e-9f) return;

    // 3. Finite-anchor bias-corrected cross-space innovation:
    //    Delta = rho_B * [(Z_B(z^B) - Z_B(z_hat^B)) - (Z_A(z^A) - Z_A(z_hat^A))]
    matvec_rows(proto_a.data(), k_routable, dim_a, z_primary, s.s_a);
    matvec_rows(proto_a.data(), k_routable, dim_a, s.z_hat_a, s.sh_a);
    matvec_rows(proto_b.data(), k_routable, dim_b, s.sec_z.z, s.s_b);
    matvec_rows(proto_b.data(), k_routable, dim_b, s.z_hat_b, s.sh_b);

    const float sd_a = detail::standardize_inplace(s.s_a, k_routable);
    detail::center_scale_inplace(s.sh_a, k_routable, sd_a);
    const float sd_b = detail::standardize_inplace(s.s_b, k_routable);
    detail::center_scale_inplace(s.sh_b, k_routable, sd_b);

    const float scale = opt.lambda * detail::rms_dispersion(logits, k_routable) * rho_b;
    for (size_t i = 0; i < k_routable; ++i) {
      const float innov = (s.s_b[i] - s.sh_b[i]) - (s.s_a[i] - s.sh_a[i]);
      logits[i] += scale * innov;
    }
  }
};

/// Combined immutable RCU shadow payload attached to Published (nullptr when disabled).
struct ShadowPublished {
  std::shared_ptr<const LexicalShadowSnapshot> lexical;
  std::shared_ptr<const TableShadowSnapshot> table_view;

  void apply(const char* text, size_t len, const float* z_primary, size_t k_routable,
             ShadowScratch& s, float* logits, float* inout_max_proto = nullptr) const noexcept {
    if (lexical) lexical->apply(text, len, z_primary, k_routable, s, logits, inout_max_proto);
    if (table_view) table_view->apply(text, len, z_primary, k_routable, s, logits);
  }
};

/// Writer-side manager maintaining support texts and anchor corpora to compile immutable ShadowPublished snapshots.
class ShadowManager {
 public:
  struct SupportDoc {
    uint64_t id = 0;
    uint32_t cls = 0;
    std::string text;
  };

  bool active() const noexcept { return lex_enabled_ || table_enabled_; }
  bool lexical_enabled() const noexcept { return lex_enabled_; }
  bool table_enabled() const noexcept { return table_enabled_; }

  void clear_all() {
    lex_enabled_ = false;
    table_enabled_ = false;
    sec_pin_.reset();
    sec_view_ = TableView();
    lex_anchors_.clear();
    table_anchors_.clear();
  }

  void add_support(uint64_t id, uint32_t cls, const char* text, size_t len) {
    if (id == 0 || !text || len == 0) return;
    supports_.push_back({id, cls, std::string(text, len)});
  }

  void remove_support(uint64_t id) {
    for (size_t i = 0; i < supports_.size(); ++i) {
      if (supports_[i].id == id) {
        supports_[i] = std::move(supports_.back());
        supports_.pop_back();
        return;
      }
    }
  }

  void remove_class_supports(uint32_t cls) {
    size_t dst = 0;
    for (size_t i = 0; i < supports_.size(); ++i)
      if (supports_[i].cls != cls) supports_[dst++] = std::move(supports_[i]);
    supports_.resize(dst);
  }

  void reset_supports() { supports_.clear(); }

  void configure_lexical(const std::vector<std::string>& anchors, const LexicalShadowOptions& opt) {
    lex_opt_ = opt;
    lex_opt_.max_anchors = std::min<uint32_t>(std::max(opt.max_anchors, 1u), kMaxShadowAnchors);
    lex_opt_.top_k = std::min<uint32_t>(std::max(opt.top_k, 1u), kMaxShadowTopK);
    lex_anchors_ = anchors;
    if (lex_anchors_.size() > lex_opt_.max_anchors) lex_anchors_.resize(lex_opt_.max_anchors);
    lex_enabled_ = true;
  }

  void disable_lexical() {
    lex_enabled_ = false;
    lex_anchors_.clear();
  }

  Status configure_table(std::shared_ptr<const void> sec_pin, const TableView& sec_view,
                         const std::vector<std::string>& anchors, const TableShadowOptions& opt) {
    if (!sec_pin || sec_view.dim == 0) return Status::kInvalidArgument;
    table_opt_ = opt;
    table_opt_.max_anchors = std::min<uint32_t>(std::max(opt.max_anchors, 1u), kMaxShadowAnchors);
    table_opt_.top_k = std::min<uint32_t>(std::max(opt.top_k, 1u), kMaxShadowTopK);
    sec_pin_ = std::move(sec_pin);
    sec_view_ = sec_view;
    table_anchors_ = anchors;
    if (table_anchors_.size() > table_opt_.max_anchors) table_anchors_.resize(table_opt_.max_anchors);
    table_enabled_ = true;
    return Status::kOk;
  }

  void disable_table() {
    table_enabled_ = false;
    sec_pin_.reset();
    sec_view_ = TableView();
    table_anchors_.clear();
  }

  /// Compiles a fresh immutable ShadowPublished snapshot matching `routable` (returns nullptr when disabled).
  std::shared_ptr<const ShadowPublished> build_snapshot(
      const TableView& primary_view, const std::vector<uint32_t>& routable) const {
    if (!active() || routable.size() <= 1 || supports_.empty()) return nullptr;
    auto out = std::make_shared<ShadowPublished>();
    if (lex_enabled_) out->lexical = build_lexical(primary_view, routable);
    if (table_enabled_ && sec_pin_) out->table_view = build_table(primary_view, routable);
    if (!out->lexical && !out->table_view) return nullptr;
    return out;
  }

 private:
  static std::vector<uint64_t> unique_word_pair_terms(const std::string& text, ShadowScratch& sc,
                                                       size_t* out_nc = nullptr,
                                                       std::unordered_map<uint64_t, uint8_t>* code_map = nullptr) {
    const size_t m = detail::extract_causal_word_pairs(text.data(), text.size(), sc, out_nc);
    if (code_map) {
      for (size_t i = 0; i < m; ++i)
        if (sc.q_is_code[i]) (*code_map)[sc.q_keys[i]] = 1u;
    }
    std::vector<uint64_t> terms(sc.q_keys, sc.q_keys + m);
    std::sort(terms.begin(), terms.end());
    terms.erase(std::unique(terms.begin(), terms.end()), terms.end());
    return terms;
  }

  std::shared_ptr<const LexicalShadowSnapshot> build_lexical(
      const TableView& primary_view, const std::vector<uint32_t>& routable) const {
    const size_t kr = routable.size();
    std::vector<int32_t> cls_to_r(kMaxClasses, -1);
    for (size_t r = 0; r < kr; ++r)
      if (routable[r] < kMaxClasses) cls_to_r[routable[r]] = int32_t(r);

    // Gather anchor texts (explicit anchors if provided, else auto-seeded from support texts ordered by id)
    std::vector<const std::string*> anc_texts;
    std::vector<size_t> sup_order(supports_.size());
    for (size_t i = 0; i < supports_.size(); ++i) sup_order[i] = i;
    std::sort(sup_order.begin(), sup_order.end(),
              [&](size_t a, size_t b) { return supports_[a].id < supports_[b].id; });

    if (!lex_anchors_.empty()) {
      const size_t cap = std::min<size_t>(lex_anchors_.size(), lex_opt_.max_anchors);
      anc_texts.reserve(cap);
      for (size_t i = 0; i < cap; ++i) anc_texts.push_back(&lex_anchors_[i]);
    } else {
      const size_t cap = std::min<size_t>(sup_order.size(), lex_opt_.max_anchors);
      anc_texts.reserve(cap);
      for (size_t i = 0; i < cap; ++i) anc_texts.push_back(&supports_[sup_order[i]].text);
    }
    if (anc_texts.empty()) return nullptr;

    std::unique_ptr<ShadowScratch> sc(new ShadowScratch);
    Scratch enc_scr;
    Encoding enc;

    // Encode valid primary anchors and extract their lexical term sets
    auto snap = std::make_shared<LexicalShadowSnapshot>();
    snap->opt = lex_opt_;
    snap->dim = primary_view.dim;

    std::vector<std::vector<uint64_t>> anc_terms;
    std::vector<size_t> anc_ncontent;
    anc_terms.reserve(anc_texts.size());
    anc_ncontent.reserve(anc_texts.size());
    for (const std::string* t : anc_texts) {
      encode(primary_view, t->data(), t->size(), enc_scr, &enc);
      if (enc.hits == 0) continue;
      alignas(32) int8_t q8[kMaxDim];
      const float step = quantize_i8(enc.z, primary_view.dim, q8);
      snap->anc_q8.insert(snap->anc_q8.end(), q8, q8 + primary_view.dim);
      snap->anc_sum128.push_back(row_sum128_i8(q8, primary_view.dim));
      snap->anc_scale.push_back(step);
      size_t nc_a = 0;
      anc_terms.push_back(unique_word_pair_terms(*t, *sc, &nc_a));
      anc_ncontent.push_back(nc_a);
      if (snap->anc_scale.size() >= lex_opt_.max_anchors) break;
    }
    snap->n_anchors = uint32_t(snap->anc_scale.size());
    if (snap->n_anchors == 0) return nullptr;

    // Extract support term sets for routable classes
    struct SupTerms {
      uint32_t r_idx;
      std::vector<uint64_t> terms;
    };
    std::unordered_map<uint64_t, uint8_t> code_keys;
    std::vector<SupTerms> sup_terms;
    sup_terms.reserve(sup_order.size());
    std::vector<uint32_t> cls_counts(kr, 0);
    for (size_t idx : sup_order) {
      const SupportDoc& sd = supports_[idx];
      if (sd.cls >= kMaxClasses || cls_to_r[sd.cls] < 0) continue;
      const uint32_t ri = uint32_t(cls_to_r[sd.cls]);
      sup_terms.push_back({ri, unique_word_pair_terms(sd.text, *sc, nullptr, &code_keys)});
      ++cls_counts[ri];
    }
    if (sup_terms.empty()) return nullptr;

    // Count per-document DF and exact per-class DF across routable classes
    std::unordered_map<uint64_t, uint32_t> df_map;
    std::unordered_map<uint64_t, uint32_t> cls_df_map;
    {
      std::vector<std::vector<uint64_t>> by_cls_terms(kr);
      for (const auto& st : sup_terms)
        by_cls_terms[st.r_idx].insert(by_cls_terms[st.r_idx].end(), st.terms.begin(), st.terms.end());
      for (size_t r = 0; r < kr; ++r) {
        auto& v = by_cls_terms[r];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        for (uint64_t h : v) ++cls_df_map[h];
      }
    }
    size_t n_df_docs = 0;
    double total_dl = 0.0;
    const auto count_doc = [&](const std::vector<uint64_t>& ts) {
      ++n_df_docs;
      total_dl += double(std::max<size_t>(ts.size(), 1));
      for (uint64_t h : ts) ++df_map[h];
    };
    if (!lex_anchors_.empty()) {
      for (const auto& ts : anc_terms) count_doc(ts);
      for (const auto& st : sup_terms)
        for (uint64_t h : st.terms)
          if (df_map.find(h) == df_map.end()) df_map.emplace(h, 0u);
    } else {
      for (const auto& st : sup_terms) count_doc(st.terms);
    }
    const double avgdl = std::max(1.0, total_dl / double(std::max<size_t>(n_df_docs, 1)));
    const uint32_t max_in_cls = std::max<uint32_t>(1u, uint32_t(float(kr) * lex_opt_.max_rare_df));
    const uint32_t max_oov_cls = std::max<uint32_t>(1u, uint32_t(kr / 8));

    // Select strictly .spnx-OOV identifiers (full weight) + ultra-specific in-table terms (<= max(1, K/40) classes)
    struct TermInfo {
      float prof_idf = 0.f;
      float rare_idf = 0.f;
    };
    std::unordered_map<uint64_t, TermInfo> vocab;
    vocab.reserve(cls_df_map.size());
    Hit dummy_hit;
    for (const auto& kv : cls_df_map) {
      const uint64_t h = kv.first;
      const uint32_t cdf = kv.second;
      if (cdf == 0 || cdf >= kr) continue;
      const bool is_code = code_keys.find(h) != code_keys.end();
      const bool is_oov = is_code || (lookup(primary_view, &h, 1, &dummy_hit) == 0);
      const float avg_shots = float(sup_terms.size()) / float(std::max<size_t>(kr, 1));
      if (is_oov) {
        if (cdf > (is_code ? max_oov_cls : max_in_cls)) continue;
        const uint32_t ddf = df_map.count(h) ? df_map[h] : 1u;
        const double eff_n = double(std::max<size_t>(n_df_docs, 64));
        // Code tokens (underscores/alphanumeric SKUs) get full 1.0 weight at any shot count;
        // pure-letter OOV words (often covered by .spnx character subwords, e.g. Japanese Kanji compounds) get gentle weight at 1-shot.
        const float w_mult = is_code ? 1.0f : (avg_shots < 1.5f ? 0.20f : 0.45f);
        const float idf = w_mult * float(std::log((eff_n + 1.0) / (double(ddf) + 0.5)));
        if (idf > 0.f) vocab.emplace(h, TermInfo{idf, idf});
      } else {
        if (avg_shots < 1.5f || cdf > max_in_cls || lex_opt_.in_table_weight <= 0.f) continue;
        const uint32_t ddf = df_map.count(h) ? df_map[h] : cdf;
        const double prior = (double(ddf) + 0.5) / (double(n_df_docs) + 1.0);
        if (prior > double(std::max(lex_opt_.max_rare_df, 2.5f / float(n_df_docs + 1)))) continue;
        const float idf = float(std::log(1.0 / prior));
        const float ridf = lex_opt_.in_table_weight * idf;
        if (ridf > 0.f) vocab.emplace(h, TermInfo{ridf, ridf});
      }
    }
    if (vocab.empty()) return nullptr;

    std::vector<std::unordered_map<uint64_t, float>> cls_prof(kr);
    for (const auto& st : sup_terms) {
      const double dl = double(std::max<size_t>(st.terms.size(), 1));
      const double denom = 1.0 + double(lex_opt_.k1) * (1.0 - double(lex_opt_.b) + double(lex_opt_.b) * (dl / avgdl));
      const float doc_scale = float(((double(lex_opt_.k1) + 1.0) / std::max(denom, 1e-12)) /
                                    double(std::max(cls_counts[st.r_idx], 1u)));
      auto& mp = cls_prof[st.r_idx];
      for (uint64_t h : st.terms) {
        const auto it = vocab.find(h);
        if (it != vocab.end()) mp[h] += doc_scale * it->second.prof_idf;
      }
    }

    // L2-normalize each class BM25 profile and invert into hash -> postings
    std::unordered_map<uint64_t, std::vector<LexicalShadowSnapshot::Posting>> inv_map;
    inv_map.reserve(vocab.size());
    for (size_t r = 0; r < kr; ++r) {
      double n2 = 0.0;
      for (const auto& kv : cls_prof[r]) n2 += double(kv.second) * double(kv.second);
      if (!(n2 > 1e-24)) continue;
      const float inv_n = float(1.0 / std::sqrt(n2));
      for (auto& kv : cls_prof[r]) {
        kv.second *= inv_n;
        inv_map[kv.first].push_back({uint16_t(r), 0u, kv.second});
      }
    }
    if (inv_map.empty()) return nullptr;

    // Pack flat power-of-2 open-addressed hash table (<= 50% load factor)
    uint32_t cap = 64;
    while (cap < uint32_t(inv_map.size()) * 2u) cap <<= 1u;
    snap->slot_mask = cap - 1u;
    snap->table.assign(cap, LexicalShadowSnapshot::Slot{});
    for (auto& kv : inv_map) {
      const uint64_t key = kv.first;
      auto& vec = kv.second;
      std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) { return a.routable_idx < b.routable_idx; });
      const uint32_t off = uint32_t(snap->postings.size());
      snap->postings.insert(snap->postings.end(), vec.begin(), vec.end());
      const float ridf = vocab[key].rare_idf;
      uint32_t idx = uint32_t((key ^ (key >> 31)) * 0x9e3779b97f4a7c15ull) & snap->slot_mask;
      while (snap->table[idx].key != 0) idx = (idx + 1u) & snap->slot_mask;
      snap->table[idx] = {key, ridf, off, uint32_t(vec.size())};
    }

    // Precompute sparse CSR anchor-to-class unit-cosine votes P*_{m, c} in [0, 1] (exact scale match to v_act)
    snap->anc_ptr.assign(size_t(snap->n_anchors) + 1, 0u);
    std::vector<float> row_scores(kr, 0.f);
    std::vector<uint16_t> touched;
    touched.reserve(64);
    for (uint32_t m = 0; m < snap->n_anchors; ++m) {
      touched.clear();
      double anc_qnorm2 = 0.0;
      size_t anc_matched = 0;
      for (uint64_t key : anc_terms[m]) {
        uint32_t idx = uint32_t((key ^ (key >> 31)) * 0x9e3779b97f4a7c15ull) & snap->slot_mask;
        for (;;) {
          const auto& sl = snap->table[idx];
          if (sl.key == 0) break;
          if (sl.key == key) {
            ++anc_matched;
            const float qw = sl.rare_idf;
            anc_qnorm2 += double(qw) * double(qw);
            const auto* p = snap->postings.data() + sl.post_off;
            for (uint32_t j = 0; j < sl.post_len; ++j) {
              const uint16_t ci = p[j].routable_idx;
              if (row_scores[ci] == 0.f) touched.push_back(ci);
              row_scores[ci] += qw * p[j].weight;
            }
            break;
          }
          idx = (idx + 1u) & snap->slot_mask;
        }
      }
      const size_t anc_unm = anc_ncontent[m] > anc_matched ? (anc_ncontent[m] - anc_matched) : 0;
      const double anc_mean_w2 = anc_qnorm2 / double(std::max<size_t>(anc_matched, 1));
      const double full_an2 = anc_qnorm2 + 0.35 * double(anc_unm) * anc_mean_w2;
      const float inv_an = full_an2 > 1e-24 ? float(1.0 / std::sqrt(full_an2)) : 0.f;
      std::sort(touched.begin(), touched.end());
      for (uint16_t ci : touched) {
        const float sc_val = row_scores[ci] * inv_an;
        if (sc_val > 1e-9f) {
          snap->anc_cls.push_back(ci);
          snap->anc_val.push_back(sc_val);
        }
        row_scores[ci] = 0.f;
      }
      snap->anc_ptr[m + 1] = uint32_t(snap->anc_cls.size());
    }
    return snap;
  }

  std::shared_ptr<const TableShadowSnapshot> build_table(
      const TableView& primary_view, const std::vector<uint32_t>& routable) const {
    const TableView sec_view = sec_view_;
    const size_t kr = routable.size();
    std::vector<int32_t> cls_to_r(kMaxClasses, -1);
    for (size_t r = 0; r < kr; ++r)
      if (routable[r] < kMaxClasses) cls_to_r[routable[r]] = int32_t(r);

    std::vector<size_t> sup_order(supports_.size());
    for (size_t i = 0; i < supports_.size(); ++i) sup_order[i] = i;
    std::sort(sup_order.begin(), sup_order.end(),
              [&](size_t a, size_t b) { return supports_[a].id < supports_[b].id; });

    std::vector<const std::string*> anc_texts;
    if (!table_anchors_.empty()) {
      const size_t cap = std::min<size_t>(table_anchors_.size(), table_opt_.max_anchors);
      for (size_t i = 0; i < cap; ++i) anc_texts.push_back(&table_anchors_[i]);
    } else {
      const size_t cap = std::min<size_t>(sup_order.size(), table_opt_.max_anchors);
      for (size_t i = 0; i < cap; ++i) anc_texts.push_back(&supports_[sup_order[i]].text);
    }
    if (anc_texts.empty()) return nullptr;

    auto snap = std::make_shared<TableShadowSnapshot>();
    snap->opt = table_opt_;
    snap->sec_view = sec_view_;
    snap->sec_pin = sec_pin_;
    snap->dim_a = primary_view.dim;
    snap->dim_b = sec_view.dim;

    Scratch scr_a, scr_b;
    Encoding ea, eb;
    for (const std::string* t : anc_texts) {
      encode(primary_view, t->data(), t->size(), scr_a, &ea);
      encode(sec_view, t->data(), t->size(), scr_b, &eb);
      if (ea.hits == 0 || eb.hits == 0) continue;
      snap->anc_a.insert(snap->anc_a.end(), ea.z, ea.z + snap->dim_a);
      snap->anc_b.insert(snap->anc_b.end(), eb.z, eb.z + snap->dim_b);
      if (snap->anc_a.size() / snap->dim_a >= table_opt_.max_anchors) break;
    }
    snap->n_anchors = uint32_t(snap->anc_a.size() / snap->dim_a);
    if (snap->n_anchors == 0) return nullptr;

    std::vector<double> sum_a(kr * snap->dim_a, 0.0), sum_b(kr * snap->dim_b, 0.0);
    for (size_t idx : sup_order) {
      const SupportDoc& sd = supports_[idx];
      if (sd.cls >= kMaxClasses || cls_to_r[sd.cls] < 0) continue;
      const size_t ri = size_t(cls_to_r[sd.cls]);
      encode(primary_view, sd.text.data(), sd.text.size(), scr_a, &ea);
      if (ea.hits > 0) {
        double* da = &sum_a[ri * snap->dim_a];
        for (uint32_t j = 0; j < snap->dim_a; ++j) da[j] += double(ea.z[j]);
      }
      encode(sec_view, sd.text.data(), sd.text.size(), scr_b, &eb);
      if (eb.hits > 0) {
        double* db = &sum_b[ri * snap->dim_b];
        for (uint32_t j = 0; j < snap->dim_b; ++j) db[j] += double(eb.z[j]);
      }
    }

    snap->proto_a.assign(kr * snap->dim_a, 0.f);
    snap->proto_b.assign(kr * snap->dim_b, 0.f);
    for (size_t r = 0; r < kr; ++r) {
      double na2 = 0.0, nb2 = 0.0;
      for (uint32_t j = 0; j < snap->dim_a; ++j) na2 += sum_a[r * snap->dim_a + j] * sum_a[r * snap->dim_a + j];
      for (uint32_t j = 0; j < snap->dim_b; ++j) nb2 += sum_b[r * snap->dim_b + j] * sum_b[r * snap->dim_b + j];
      const double inv_a = na2 > 1e-24 ? 1.0 / std::sqrt(na2) : 0.0;
      const double inv_b = nb2 > 1e-24 ? 1.0 / std::sqrt(nb2) : 0.0;
      for (uint32_t j = 0; j < snap->dim_a; ++j) snap->proto_a[r * snap->dim_a + j] = float(sum_a[r * snap->dim_a + j] * inv_a);
      for (uint32_t j = 0; j < snap->dim_b; ++j) snap->proto_b[r * snap->dim_b + j] = float(sum_b[r * snap->dim_b + j] * inv_b);
    }
    return snap;
  }

  bool lex_enabled_ = false;
  bool table_enabled_ = false;
  LexicalShadowOptions lex_opt_;
  TableShadowOptions table_opt_;
  TableView sec_view_;
  std::shared_ptr<const void> sec_pin_;
  std::vector<std::string> lex_anchors_;
  std::vector<std::string> table_anchors_;
  std::vector<SupportDoc> supports_;
};

}  // namespace spinarc
