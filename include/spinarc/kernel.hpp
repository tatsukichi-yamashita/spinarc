// Spinarc v1.0 kernels: tag match, bucket lookup, int4 x u7 accumulation, int8 head scoring, and writer float SIMD.
//
// Every integer result is bit-for-bit identical across Scalar, x86-64 AVX2, x86-64 AVX-512 BW+VNNI, ARM64 NEON
// (with and without DotProd), and WebAssembly SIMD128.
#pragma once
#include <algorithm>
#include <cmath>
#include "format.hpp"

#if defined(SPN_FORCE_SCALAR)
#define SPN_SCALAR 1
#elif defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__) && defined(__FMA__)
#define SPN_AVX512 1
#define SPN_AVX2 1
#include <immintrin.h>
#elif defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define SPN_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#define SPN_NEON 1
#include <arm_neon.h>
#elif defined(__wasm_simd128__)
#define SPN_WASM 1
#include <wasm_simd128.h>
#else
#define SPN_SCALAR 1
#endif

#if defined(__GNUC__) || defined(__clang__)
#define SPN_PREFETCH(p) __builtin_prefetch(p)
#define SPN_CTZ(x) uint32_t(__builtin_ctz(x))
#define SPN_CTZ64(x) uint32_t(__builtin_ctzll(x))
#else
#define SPN_PREFETCH(p) ((void)(p))
inline uint32_t SPN_CTZ(uint32_t x) { uint32_t n = 0; while (!(x & 1u)) { x >>= 1; ++n; } return n; }
inline uint32_t SPN_CTZ64(uint64_t x) { uint32_t n = 0; while (!(x & 1ull)) { x >>= 1; ++n; } return n; }
#endif

namespace spinarc {

/// Where lookups go. Base and tenant memory are separate allocations or mappings; no address adjacency is required.
/// The two-entry tables are indexed by a flag, so there is no data-dependent branch and nothing is left to the compiler.
struct TableView {
  uintptr_t bucket_base[2] = {0, 0};  // [0] base index, [1] tenant buckets
  uintptr_t row_base[2] = {0, 0};     // [1] is biased by -base_rows * row_bytes
  const uint16_t* remap = nullptr;    // null: no tenant delta
  uint32_t mask = 0, base_rows = 0, row_bytes = 0, dim = 0;
  uint64_t seed = 0;
  float unit = 0.f;
  const float* mean = nullptr;
};

inline TableView make_view(const BaseTable& b) noexcept {
  TableView v;
  v.bucket_base[0] = v.bucket_base[1] = reinterpret_cast<uintptr_t>(b.index);
  v.row_base[0] = v.row_base[1] = reinterpret_cast<uintptr_t>(b.rows);
  v.mask = b.mask;
  v.base_rows = b.header->n_rows;
  v.row_bytes = b.header->dim / 2;
  v.dim = b.header->dim;
  v.seed = b.header->hash_seed;
  v.unit = b.header->unit;
  v.mean = b.mean;
  return v;
}
inline TableView make_view(const BaseTable& b, const DeltaTable& d) noexcept {
  TableView v = make_view(b);
  v.remap = d.remap;
  if (d.mean) v.mean = d.mean;
  v.bucket_base[1] = reinterpret_cast<uintptr_t>(d.dirty);
  v.row_base[1] = reinterpret_cast<uintptr_t>(d.rows) - size_t(v.base_rows) * v.row_bytes;
  return v;
}

struct Hit {
  const uint8_t* row;
  uint32_t weight;
};

namespace detail {

/// Slot that holds this tag, or -1. At most one slot of a bucket can match (the builder guarantees it).
inline int match_bucket(const Bucket10& b, uint16_t lo, uint8_t hi) noexcept {
#if defined(SPN_AVX512)
  uint32_t m = uint32_t(_mm256_cmpeq_epi16_mask(
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.tag_lo)), _mm256_set1_epi16(short(lo)))) & 0x3FFu;
  while (m) {
    const uint32_t s = SPN_CTZ(m);
    if (b.tag_hi[s] == hi) return int(s);
    m &= m - 1;
  }
#elif defined(SPN_AVX2)
  const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.tag_lo));  // 10 tags + the first 6 row_lo
  uint32_t m = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, _mm256_set1_epi16(short(lo))))) & 0xFFFFFu;
  while (m) {  // two mask bits per slot
    const uint32_t s = SPN_CTZ(m) >> 1;
    if (b.tag_hi[s] == hi) return int(s);
    m &= ~(3u << (2 * s));
  }
#elif defined(SPN_NEON)
  const uint16x8_t eq = vceqq_u16(vld1q_u16(b.tag_lo), vdupq_n_u16(lo));
  uint64_t m64 = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(eq, 4)), 0);
  while (m64) {
    const uint32_t s = SPN_CTZ64(m64) >> 3;
    if (b.tag_hi[s] == hi) return int(s);
    m64 &= ~(0xFFull << (8 * s));
  }
  if (b.tag_lo[8] == lo && b.tag_hi[8] == hi) return 8;
  if (b.tag_lo[9] == lo && b.tag_hi[9] == hi) return 9;
#else
#if defined(SPN_WASM)
  uint32_t m = uint32_t(wasm_i16x8_bitmask(wasm_i16x8_eq(wasm_v128_load(b.tag_lo), wasm_i16x8_splat(short(lo)))));
  m |= uint32_t(b.tag_lo[8] == lo) << 8 | uint32_t(b.tag_lo[9] == lo) << 9;
#else
  uint32_t m = 0;
  for (uint32_t s = 0; s < kSlots; ++s) m |= uint32_t(b.tag_lo[s] == lo) << s;
#endif
  while (m) {
    const uint32_t s = SPN_CTZ(m);
    if (b.tag_hi[s] == hi) return int(s);
    m &= m - 1;
  }
#endif
  return -1;
}

template <bool kOverlay>
inline const Bucket10* bucket_at(const TableView& t, uint32_t b) noexcept {
  if (!kOverlay) return reinterpret_cast<const Bucket10*>(t.bucket_base[0]) + b;
  const uint32_t v = t.remap[b];
  return reinterpret_cast<const Bucket10*>(t.bucket_base[v >> 15] + size_t(v & 0x7FFFu) * sizeof(Bucket10));
}

template <bool kOverlay>
size_t lookup_impl(const TableView& t, const uint64_t* keys, size_t n, Hit* out) noexcept {
  constexpr size_t kAhead = 12;
  const Bucket10* ring[16];
  size_t k = 0;
  for (size_t i = 0; i < n && i < kAhead; ++i) {
    ring[i] = bucket_at<kOverlay>(t, bucket1(reseed(keys[i], t.seed), t.mask));
    SPN_PREFETCH(ring[i]);
  }
  for (size_t i = 0; i < n; ++i) {
    if (i + kAhead < n) {
      const Bucket10* p = bucket_at<kOverlay>(t, bucket1(reseed(keys[i + kAhead], t.seed), t.mask));
      ring[(i + kAhead) & 15] = p;
      SPN_PREFETCH(p);
    }
    const uint64_t h = reseed(keys[i], t.seed);
    const uint16_t lo = tag_low(h);
    const uint8_t hi = tag_high(h);
    const Bucket10* b = ring[i & 15];
    int slot = match_bucket(*b, lo, hi);
    if (slot < 0) {
      if (!(b->spill & spill_bit(h))) continue;
      b = bucket_at<kOverlay>(t, bucket2(h, t.mask));
      slot = match_bucket(*b, lo, uint8_t(hi | 1u));
      if (slot < 0) continue;
    }
    const uint32_t s = uint32_t(slot), row = entry_row(*b, s);
    const auto* p = reinterpret_cast<const uint8_t*>(t.row_base[kOverlay && row >= t.base_rows] + size_t(row) * t.row_bytes);
    SPN_PREFETCH(p);
    SPN_PREFETCH(p + 64);
    out[k++] = {p, entry_weight(*b, s)};
  }
  return k;
}

}  // namespace detail

/// Resolves `n` feature keys; `out` needs room for `n` hits. Returns the number of hits.
inline size_t lookup(const TableView& t, const uint64_t* keys, size_t n, Hit* out) noexcept {
  return t.remap ? detail::lookup_impl<true>(t, keys, n, out) : detail::lookup_impl<false>(t, keys, n, out);
}

namespace detail {
template <bool kOverlay>
size_t lookup_causal_impl(const TableView& t, const uint64_t* keys, const uint8_t* mult_q6, size_t n,
                          Hit* out, size_t* out_matched, uint64_t* out_mass_q12) noexcept {
  constexpr size_t kAhead = 12;
  const Bucket10* ring[16];
  size_t k = 0, matched = 0;
  uint64_t mass = 0;
  for (size_t i = 0; i < n && i < kAhead; ++i) {
    ring[i] = bucket_at<kOverlay>(t, bucket1(reseed(keys[i], t.seed), t.mask));
    SPN_PREFETCH(ring[i]);
  }
  for (size_t i = 0; i < n; ++i) {
    if (i + kAhead < n) {
      const Bucket10* p = bucket_at<kOverlay>(t, bucket1(reseed(keys[i + kAhead], t.seed), t.mask));
      ring[(i + kAhead) & 15] = p;
      SPN_PREFETCH(p);
    }
    const uint64_t h = reseed(keys[i], t.seed);
    const uint16_t lo = tag_low(h);
    const uint8_t hi = tag_high(h);
    const Bucket10* b = ring[i & 15];
    int slot = match_bucket(*b, lo, hi);
    if (slot < 0) {
      if (!(b->spill & spill_bit(h))) continue;
      b = bucket_at<kOverlay>(t, bucket2(h, t.mask));
      slot = match_bucket(*b, lo, uint8_t(hi | 1u));
      if (slot < 0) continue;
    }
    const uint32_t s = uint32_t(slot), row = entry_row(*b, s);
    const uint32_t rw = entry_weight(*b, s), mq = mult_q6[i];
    ++matched;
    mass += uint64_t(mq) * uint64_t(mq);
    const uint32_t ew = (rw * mq + 32u) >> 6;
    if (ew == 0) continue;
    const auto* p = reinterpret_cast<const uint8_t*>(t.row_base[kOverlay && row >= t.base_rows] + size_t(row) * t.row_bytes);
    SPN_PREFETCH(p);
    SPN_PREFETCH(p + 64);
    out[k++] = {p, ew};
  }
  *out_matched += matched;
  *out_mass_q12 += mass;
  return k;
}
}  // namespace detail

/// Resolves `n` feature keys with Q6 causal survival weights `mult_q6[i]` in `1..64` (64 = 1.0).
inline size_t lookup_causal(const TableView& t, const uint64_t* keys, const uint8_t* mult_q6, size_t n,
                            Hit* out, size_t* out_matched, uint64_t* out_mass_q12) noexcept {
  return t.remap ? detail::lookup_causal_impl<true>(t, keys, mult_q6, n, out, out_matched, out_mass_q12)
                 : detail::lookup_causal_impl<false>(t, keys, mult_q6, n, out, out_matched, out_mass_q12);
}

/// acc[d] += sum_i weight_i * (q_i[d] + 8). Returns sum_i weight_i, which the caller needs to remove the +8 bias.
/// Row layout: in each 32-byte block, byte j holds column j in its low nibble and column j + 32 in its high nibble.
/// AVX2/WASM accumulate 16 rows into int16 (16 * 127 * 15 = 30,480); NEON accumulates 32 rows into uint16 (60,960);
/// AVX-512 VNNI accumulates 4 rows at a time directly into int32 via vpdpbusd.
inline int64_t accumulate(const Hit* hits, size_t n, uint32_t row_bytes, int32_t* acc) noexcept {
  int64_t total = 0;
  for (size_t i = 0; i < n; ++i) total += hits[i].weight;
  // Use 256-bit YMM on x86-64 even when AVX-512 is enabled to avoid 512-bit ZMM frequency/port-1 penalties.
#if 0 && defined(SPN_AVX512)
  const __m256i lo4 = _mm256_set1_epi8(0x0F);
  alignas(32) static constexpr uint8_t zero_row[128] = {0};
  const __m512i perm = _mm512_setr_epi32(0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15);
  for (uint32_t b = 0; b < row_bytes; b += 32) {
    __m512i c0 = _mm512_permutexvar_epi32(perm, _mm512_loadu_si512(acc + size_t(b) * 2));
    __m512i c1 = _mm512_permutexvar_epi32(perm, _mm512_loadu_si512(acc + size_t(b) * 2 + 16));
    __m512i c2 = _mm512_permutexvar_epi32(perm, _mm512_loadu_si512(acc + size_t(b) * 2 + 32));
    __m512i c3 = _mm512_permutexvar_epi32(perm, _mm512_loadu_si512(acc + size_t(b) * 2 + 48));
    for (size_t i = 0; i < n; i += 4) {
      const uint8_t* p0 = hits[i].row + b;
      const uint8_t* p1 = i + 1 < n ? hits[i + 1].row + b : zero_row;
      const uint8_t* p2 = i + 2 < n ? hits[i + 2].row + b : zero_row;
      const uint8_t* p3 = i + 3 < n ? hits[i + 3].row + b : zero_row;
      const uint32_t wpack = hits[i].weight | ((i + 1 < n ? hits[i + 1].weight : 0u) << 8) |
                             ((i + 2 < n ? hits[i + 2].weight : 0u) << 16) | ((i + 3 < n ? hits[i + 3].weight : 0u) << 24);
      const __m512i vw = _mm512_set1_epi32(int32_t(wpack));
      const __m256i r0 = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0)), 0xD8);
      const __m256i r1 = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1)), 0xD8);
      const __m256i r2 = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2)), 0xD8);
      const __m256i r3 = _mm256_permute4x64_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3)), 0xD8);
      const auto step32 = [&](__m256i a0, __m256i a1, __m256i a2, __m256i a3, __m512i& out_lo, __m512i& out_hi) {
        const __m256i u01_l = _mm256_unpacklo_epi8(a0, a1), u23_l = _mm256_unpacklo_epi8(a2, a3);
        const __m256i u01_h = _mm256_unpackhi_epi8(a0, a1), u23_h = _mm256_unpackhi_epi8(a2, a3);
        const __m512i q_lo = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi16(u01_l, u23_l)),
                                                _mm256_unpackhi_epi16(u01_l, u23_l), 1);
        const __m512i q_hi = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi16(u01_h, u23_h)),
                                                _mm256_unpackhi_epi16(u01_h, u23_h), 1);
        out_lo = _mm512_dpbusd_epi32(out_lo, q_lo, vw);
        out_hi = _mm512_dpbusd_epi32(out_hi, q_hi, vw);
      };
      step32(_mm256_and_si256(r0, lo4), _mm256_and_si256(r1, lo4), _mm256_and_si256(r2, lo4), _mm256_and_si256(r3, lo4), c0, c1);
      step32(_mm256_and_si256(_mm256_srli_epi16(r0, 4), lo4), _mm256_and_si256(_mm256_srli_epi16(r1, 4), lo4),
             _mm256_and_si256(_mm256_srli_epi16(r2, 4), lo4), _mm256_and_si256(_mm256_srli_epi16(r3, 4), lo4), c2, c3);
    }
    _mm512_storeu_si512(acc + size_t(b) * 2, _mm512_permutexvar_epi32(perm, c0));
    _mm512_storeu_si512(acc + size_t(b) * 2 + 16, _mm512_permutexvar_epi32(perm, c1));
    _mm512_storeu_si512(acc + size_t(b) * 2 + 32, _mm512_permutexvar_epi32(perm, c2));
    _mm512_storeu_si512(acc + size_t(b) * 2 + 48, _mm512_permutexvar_epi32(perm, c3));
  }
#elif defined(SPN_AVX2)
  const __m256i lo4 = _mm256_set1_epi8(15);
  for (size_t i = 0; i < n; i += 16) {
    const size_t r = std::min<size_t>(16, n - i), pairs = (r + 1) / 2;
    const uint8_t* row[16];
    int32_t w[8];
    for (size_t j = 0; j < pairs; ++j) {
      const Hit& a = hits[i + 2 * j];
      const bool two = 2 * j + 1 < r;
      row[2 * j] = a.row;
      row[2 * j + 1] = two ? hits[i + 2 * j + 1].row : a.row;
      const uint32_t v = a.weight | (two ? hits[i + 2 * j + 1].weight : 0u) << 8;
      w[j] = int32_t(v | v << 16);
    }
    for (uint32_t b = 0; b < row_bytes; b += 32) {
      __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
      for (size_t j = 0; j < pairs; ++j) {
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[2 * j] + b));
        const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row[2 * j + 1] + b));
        const __m256i ww = _mm256_set1_epi32(w[j]);
        const __m256i xl = _mm256_and_si256(x, lo4), yl = _mm256_and_si256(y, lo4);
        const __m256i xh = _mm256_and_si256(_mm256_srli_epi16(x, 4), lo4), yh = _mm256_and_si256(_mm256_srli_epi16(y, 4), lo4);
        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(xl, yl), ww));
        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(xl, yl), ww));
        s2 = _mm256_add_epi16(s2, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(xh, yh), ww));
        s3 = _mm256_add_epi16(s3, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(xh, yh), ww));
      }
      int32_t* o = acc + size_t(b) * 2;
      auto add = [&](size_t at, __m128i v) {
        auto* p = reinterpret_cast<__m256i*>(o + at);
        _mm256_storeu_si256(p, _mm256_add_epi32(_mm256_loadu_si256(p), _mm256_cvtepi16_epi32(v)));
      };
      add(0, _mm256_castsi256_si128(s0));
      add(8, _mm256_castsi256_si128(s1));
      add(16, _mm256_extracti128_si256(s0, 1));
      add(24, _mm256_extracti128_si256(s1, 1));
      add(32, _mm256_castsi256_si128(s2));
      add(40, _mm256_castsi256_si128(s3));
      add(48, _mm256_extracti128_si256(s2, 1));
      add(56, _mm256_extracti128_si256(s3, 1));
    }
  }
#elif defined(SPN_NEON)
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  for (size_t i = 0; i < n; i += 32) {
    const size_t r = std::min<size_t>(32, n - i);
    for (uint32_t b = 0; b < row_bytes; b += 32) {
      uint16x8_t s0 = vdupq_n_u16(0), s1 = s0, s2 = s0, s3 = s0;
      uint16x8_t s4 = s0, s5 = s0, s6 = s0, s7 = s0;
      for (size_t j = 0; j < r; ++j) {
        const uint8_t* p = hits[i + j].row + b;
        const uint8x16_t w16 = vdupq_n_u8(uint8_t(hits[i + j].weight));
        const uint8x8_t w8 = vget_low_u8(w16);
        const uint8x16_t v0 = vld1q_u8(p), v1 = vld1q_u8(p + 16);
        const uint8x16_t xl0 = vandq_u8(v0, mask0f), xl1 = vandq_u8(v1, mask0f);
        const uint8x16_t xh0 = vshrq_n_u8(v0, 4), xh1 = vshrq_n_u8(v1, 4);
        s0 = vmlal_u8(s0, vget_low_u8(xl0), w8);
        s1 = vmlal_high_u8(s1, xl0, w16);
        s2 = vmlal_u8(s2, vget_low_u8(xl1), w8);
        s3 = vmlal_high_u8(s3, xl1, w16);
        s4 = vmlal_u8(s4, vget_low_u8(xh0), w8);
        s5 = vmlal_high_u8(s5, xh0, w16);
        s6 = vmlal_u8(s6, vget_low_u8(xh1), w8);
        s7 = vmlal_high_u8(s7, xh1, w16);
      }
      int32_t* o = acc + size_t(b) * 2;
      const auto flush8 = [&](size_t at, uint16x8_t s) {
        vst1q_s32(o + at, vreinterpretq_s32_u32(vaddw_u16(vreinterpretq_u32_s32(vld1q_s32(o + at)), vget_low_u16(s))));
        vst1q_s32(o + at + 4, vreinterpretq_s32_u32(vaddw_high_u16(vreinterpretq_u32_s32(vld1q_s32(o + at + 4)), s)));
      };
      flush8(0, s0); flush8(8, s1); flush8(16, s2); flush8(24, s3);
      flush8(32, s4); flush8(40, s5); flush8(48, s6); flush8(56, s7);
    }
  }
#elif defined(SPN_WASM)
  const v128_t lo4 = wasm_i8x16_splat(15);
  for (size_t i = 0; i < n; i += 16) {
    const size_t r = std::min<size_t>(16, n - i);
    for (uint32_t b = 0; b < row_bytes; b += 16) {
      v128_t s0 = wasm_i16x8_splat(0), s1 = s0, s2 = s0, s3 = s0;
      for (size_t j = 0; j < r; ++j) {
        const v128_t x = wasm_v128_load(hits[i + j].row + b), w = wasm_i8x16_splat(int8_t(hits[i + j].weight));
        const v128_t xl = wasm_v128_and(x, lo4), xh = wasm_u8x16_shr(x, 4);
        s0 = wasm_i16x8_add(s0, wasm_u16x8_extmul_low_u8x16(xl, w));
        s1 = wasm_i16x8_add(s1, wasm_u16x8_extmul_high_u8x16(xl, w));
        s2 = wasm_i16x8_add(s2, wasm_u16x8_extmul_low_u8x16(xh, w));
        s3 = wasm_i16x8_add(s3, wasm_u16x8_extmul_high_u8x16(xh, w));
      }
      int32_t* o = acc + size_t(b / 32) * 64 + b % 32;
      auto add = [&](size_t at, v128_t v) {
        wasm_v128_store(o + at, wasm_i32x4_add(wasm_v128_load(o + at), wasm_i32x4_extend_low_i16x8(v)));
        wasm_v128_store(o + at + 4, wasm_i32x4_add(wasm_v128_load(o + at + 4), wasm_i32x4_extend_high_i16x8(v)));
      };
      add(0, s0);
      add(8, s1);
      add(32, s2);
      add(40, s3);
    }
  }
#else
  for (size_t i = 0; i < n; ++i) {
    const uint8_t* p = hits[i].row;
    const int32_t w = int32_t(hits[i].weight);
    for (uint32_t b = 0; b < row_bytes; b += 32) {
      int32_t* o = acc + size_t(b) * 2;
      for (uint32_t j = 0; j < 32; ++j) o[j] += w * (p[b + j] & 15);
      for (uint32_t j = 0; j < 32; ++j) o[j + 32] += w * (p[b + j] >> 4);
    }
  }
#endif
  return total;
}

/// Packs one row of quantised values q in [-8, 7] into the layout above.
inline void pack_row(const int8_t* q, uint32_t dim, uint8_t* out) noexcept {
  for (uint32_t b = 0; b < dim / 2; b += 32)
    for (uint32_t j = 0; j < 32; ++j) out[b + j] = uint8_t((q[2 * b + j] + 8) | (q[2 * b + j + 32] + 8) << 4);
}

/// Dot product of two int8 vectors with |v| <= 127; dim is a multiple of 32 (64+ for tables).
inline int32_t dot_i8(const int8_t* a, const int8_t* b, uint32_t dim) noexcept {
#if defined(SPN_AVX512)
  const __m512i flip = _mm512_set1_epi8(char(0x80)), ones = _mm512_set1_epi8(1);
  __m512i acc = _mm512_setzero_si512(), bsum = _mm512_setzero_si512();
  uint32_t j = 0;
  for (; j + 64 <= dim; j += 64) {
    const __m512i x = _mm512_loadu_si512(a + j), y = _mm512_loadu_si512(b + j);
    acc = _mm512_dpbusd_epi32(acc, _mm512_xor_si512(x, flip), y);
    bsum = _mm512_dpbusd_epi32(bsum, ones, y);
  }
  int32_t res = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc, _mm512_slli_epi32(bsum, 7)));
  for (; j < dim; ++j) res += int32_t(a[j]) * b[j];
  return res;
#elif defined(SPN_AVX2)
  __m256i s = _mm256_setzero_si256();
  const __m256i one = _mm256_set1_epi16(1);
  for (uint32_t j = 0; j < dim; j += 32) {
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j));
    const __m256i y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
    // |x| * sign(y, x): each int16 lane is at most 2 * 127 * 127 = 32,258
    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x)), one));
  }
  const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  const __m128i q = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
  return _mm_cvtsi128_si32(_mm_add_epi32(q, _mm_shuffle_epi32(q, 0xB1)));
#elif defined(SPN_NEON)
#if defined(__ARM_FEATURE_DOTPROD)
  int32x4_t s0 = vdupq_n_s32(0), s1 = s0;
  for (uint32_t j = 0; j < dim; j += 32) {
    s0 = vdotq_s32(s0, vld1q_s8(a + j), vld1q_s8(b + j));
    s1 = vdotq_s32(s1, vld1q_s8(a + j + 16), vld1q_s8(b + j + 16));
  }
  return vaddvq_s32(vaddq_s32(s0, s1));
#else
  int32x4_t s = vdupq_n_s32(0);
  for (uint32_t j = 0; j < dim; j += 16) {
    const int8x16_t x = vld1q_s8(a + j), y = vld1q_s8(b + j);
    const int16x8_t p = vmlal_high_s8(vmull_s8(vget_low_s8(x), vget_low_s8(y)), x, y);
    s = vpadalq_s16(s, p);
  }
#if defined(__aarch64__)
  return vaddvq_s32(s);
#else
  return vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 1) + vgetq_lane_s32(s, 2) + vgetq_lane_s32(s, 3);
#endif
#endif
#elif defined(SPN_WASM)
  v128_t s = wasm_i32x4_splat(0);
  for (uint32_t j = 0; j < dim; j += 16) {
    const v128_t x = wasm_v128_load(a + j), y = wasm_v128_load(b + j);
    s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x), wasm_i16x8_extend_low_i8x16(y)));
    s = wasm_i32x4_add(s, wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x), wasm_i16x8_extend_high_i8x16(y)));
  }
  return wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) + wasm_i32x4_extract_lane(s, 2) + wasm_i32x4_extract_lane(s, 3);
#else
  int32_t s = 0;
  for (uint32_t j = 0; j < dim; ++j) s += int32_t(a[j]) * b[j];
  return s;
#endif
}

/// 128 * sum_j row[j], precomputed once when an int8 row is quantised so AVX-512VL VNNI needs no online ones-dot.
inline int32_t row_sum128_i8(const int8_t* row, uint32_t dim) noexcept {
  int32_t s = 0;
  for (uint32_t j = 0; j < dim; ++j) s += int32_t(row[j]);
  return s * 128;
}

/// Fast path when `row_sum128[r] == 128 * sum_j rows[r * dim + j]` is precomputed (HeadSnapshot::logits).
/// Uses 256-bit YMM AVX-512VL+VNNI (`_mm256_dpbusd_epi32`) with preloaded `q` blocks: zero 512-bit ZMM transitions
/// and half the VNNI instructions of un-presummed u8*i8 dot products. Bit-for-bit identical to dot_i8.
inline void dot_i8_rows_presum(const int8_t* q, const int8_t* rows, const int32_t* row_sum128,
                               size_t n, uint32_t dim, int32_t* out) noexcept {
  size_t r = 0;
#if defined(SPN_AVX512)
  if (dim <= kMaxDim && dim % 32 == 0) {
    const uint32_t nb = dim / 32;
    const __m256i flip = _mm256_set1_epi8(char(0x80));
    __m256i xu[kMaxDim / 32];
    for (uint32_t b = 0; b < nb; ++b)
      xu[b] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32)), flip);
    for (; r + 4 <= n; r += 4) {
      const int8_t* p0 = rows + r * dim;
      const int8_t* p1 = p0 + dim;
      const int8_t* p2 = p1 + dim;
      const int8_t* p3 = p2 + dim;
      __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
      for (uint32_t b = 0; b < nb; ++b) {
        const __m256i x = xu[b];
        const uint32_t j = b * 32;
        s0 = _mm256_dpbusd_epi32(s0, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j)));
        s1 = _mm256_dpbusd_epi32(s1, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j)));
        s2 = _mm256_dpbusd_epi32(s2, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + j)));
        s3 = _mm256_dpbusd_epi32(s3, x, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + j)));
      }
      const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
      const __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r),
                       _mm_sub_epi32(sum4, _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_sum128 + r))));
    }
  }
#elif defined(SPN_AVX2)
  (void)row_sum128;
  if (dim <= kMaxDim && dim % 32 == 0) {
    const uint32_t nb = dim / 32;
    const __m256i one = _mm256_set1_epi16(1);
    __m256i xv[kMaxDim / 32], av[kMaxDim / 32];
    for (uint32_t b = 0; b < nb; ++b) {
      xv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32));
      av[b] = _mm256_abs_epi8(xv[b]);
    }
    for (; r + 4 <= n; r += 4) {
      const int8_t* p0 = rows + r * dim;
      const int8_t* p1 = p0 + dim;
      const int8_t* p2 = p1 + dim;
      const int8_t* p3 = p2 + dim;
      __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
      for (uint32_t b = 0; b < nb; ++b) {
        const __m256i x = xv[b], a = av[b];
        const uint32_t j = b * 32;
        s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + j)), x)), one));
        s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + j)), x)), one));
        s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + j)), x)), one));
        s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + j)), x)), one));
      }
      const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
  }
#elif defined(SPN_NEON) && defined(__ARM_FEATURE_DOTPROD)
  (void)row_sum128;
  for (; r + 4 <= n; r += 4) {
    const int8_t* p = rows + r * dim;
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    for (uint32_t j = 0; j < dim; j += 16) {
      const int8x16_t x = vld1q_s8(q + j);
      s0 = vdotq_s32(s0, x, vld1q_s8(p + j));
      s1 = vdotq_s32(s1, x, vld1q_s8(p + dim + j));
      s2 = vdotq_s32(s2, x, vld1q_s8(p + 2 * dim + j));
      s3 = vdotq_s32(s3, x, vld1q_s8(p + 3 * dim + j));
    }
    const int32x4_t h01 = vpaddq_s32(s0, s1), h23 = vpaddq_s32(s2, s3);
    vst1q_s32(out + r, vpaddq_s32(h01, h23));
  }
#else
  (void)row_sum128;
#endif
  for (; r < n; ++r) out[r] = dot_i8(q, rows + r * dim, dim);
}

/// out[r] = q . rows[r] for n consecutive int8 rows (without precomputed row sums).
inline void dot_i8_rows(const int8_t* q, const int8_t* rows, size_t n, uint32_t dim, int32_t* out) noexcept {
  size_t r = 0;
#if defined(SPN_AVX512)
  if (dim <= kMaxDim && dim % 32 == 0) {
    const uint32_t nb = dim / 32;
    const __m256i flip = _mm256_set1_epi8(char(0x80)), ones = _mm256_set1_epi8(1);
    __m256i xu[kMaxDim / 32];
    for (uint32_t b = 0; b < nb; ++b)
      xu[b] = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32)), flip);
    for (; r + 4 <= n; r += 4) {
      const int8_t* p = rows + r * dim;
      __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
      __m256i b0 = a0, b1 = a0, b2 = a0, b3 = a0;
      for (uint32_t b = 0; b < nb; ++b) {
        const __m256i x = xu[b];
        const uint32_t j = b * 32;
        const __m256i y0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + j));
        const __m256i y1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + dim + j));
        const __m256i y2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2 * dim + j));
        const __m256i y3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 3 * dim + j));
        a0 = _mm256_dpbusd_epi32(a0, x, y0); b0 = _mm256_dpbusd_epi32(b0, ones, y0);
        a1 = _mm256_dpbusd_epi32(a1, x, y1); b1 = _mm256_dpbusd_epi32(b1, ones, y1);
        a2 = _mm256_dpbusd_epi32(a2, x, y2); b2 = _mm256_dpbusd_epi32(b2, ones, y2);
        a3 = _mm256_dpbusd_epi32(a3, x, y3); b3 = _mm256_dpbusd_epi32(b3, ones, y3);
      }
      const __m256i d0 = _mm256_sub_epi32(a0, _mm256_slli_epi32(b0, 7));
      const __m256i d1 = _mm256_sub_epi32(a1, _mm256_slli_epi32(b1, 7));
      const __m256i d2 = _mm256_sub_epi32(a2, _mm256_slli_epi32(b2, 7));
      const __m256i d3 = _mm256_sub_epi32(a3, _mm256_slli_epi32(b3, 7));
      const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
  }
#elif defined(SPN_AVX2)
  if (dim <= kMaxDim && dim % 32 == 0) {
    const uint32_t nb = dim / 32;
    const __m256i one = _mm256_set1_epi16(1);
    __m256i xv[kMaxDim / 32], av[kMaxDim / 32];
    for (uint32_t b = 0; b < nb; ++b) {
      xv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + b * 32));
      av[b] = _mm256_abs_epi8(xv[b]);
    }
    for (; r + 4 <= n; r += 4) {
      const int8_t* p = rows + r * dim;
      __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
      for (uint32_t b = 0; b < nb; ++b) {
        const __m256i x = xv[b], a = av[b];
        const uint32_t j = b * 32;
        const auto part = [&](const int8_t* y) {
          return _mm256_madd_epi16(_mm256_maddubs_epi16(a, _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y)), x)), one);
        };
        s0 = _mm256_add_epi32(s0, part(p + j));
        s1 = _mm256_add_epi32(s1, part(p + dim + j));
        s2 = _mm256_add_epi32(s2, part(p + 2 * dim + j));
        s3 = _mm256_add_epi32(s3, part(p + 3 * dim + j));
      }
      const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out + r), _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
    }
  }
#elif defined(SPN_NEON) && defined(__ARM_FEATURE_DOTPROD)
  for (; r + 4 <= n; r += 4) {
    const int8_t* p = rows + r * dim;
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    for (uint32_t j = 0; j < dim; j += 16) {
      const int8x16_t x = vld1q_s8(q + j);
      s0 = vdotq_s32(s0, x, vld1q_s8(p + j));
      s1 = vdotq_s32(s1, x, vld1q_s8(p + dim + j));
      s2 = vdotq_s32(s2, x, vld1q_s8(p + 2 * dim + j));
      s3 = vdotq_s32(s3, x, vld1q_s8(p + 3 * dim + j));
    }
    const int32x4_t h01 = vpaddq_s32(s0, s1), h23 = vpaddq_s32(s2, s3);
    vst1q_s32(out + r, vpaddq_s32(h01, h23));
  }
#endif
  for (; r < n; ++r) out[r] = dot_i8(q, rows + r * dim, dim);
}

/// Quantises x to q = round(x * 127 / max |x|). Returns the value of one step.
inline float quantize_i8(const float* x, uint32_t dim, int8_t* q) noexcept {
  float mx = 1e-12f;
  for (uint32_t j = 0; j < dim; ++j) mx = std::max(mx, std::fabs(x[j]));
  const float inv = 127.f / mx;
  uint32_t j = 0;
#if defined(SPN_AVX2)
  const __m256 k = _mm256_set1_ps(inv);
  const auto cvt = [&](uint32_t at) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + at), k)); };
  for (; j + 32 <= dim; j += 32) {
    const __m256i v = _mm256_packs_epi16(_mm256_packs_epi32(cvt(j), cvt(j + 8)), _mm256_packs_epi32(cvt(j + 16), cvt(j + 24)));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + j), _mm256_permutevar8x32_epi32(v, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
  }
#elif defined(SPN_NEON) && defined(__aarch64__)
  for (; j + 16 <= dim; j += 16) {
    const int32x4_t c0 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), inv));
    const int32x4_t c1 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4), inv));
    const int32x4_t c2 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 8), inv));
    const int32x4_t c3 = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 12), inv));
    const int16x8_t p0 = vcombine_s16(vqmovn_s32(c0), vqmovn_s32(c1));
    const int16x8_t p1 = vcombine_s16(vqmovn_s32(c2), vqmovn_s32(c3));
    vst1q_s8(q + j, vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1)));
  }
#endif
  for (; j < dim; ++j) q[j] = int8_t(std::lrintf(x[j] * inv));
  return mx / 127.f;
}

/// Float kernels for the writer thread (live head).
inline float dot_f32(const float* a, const float* b, size_t n) noexcept {
  size_t j = 0;
  float r = 0.f;
#if defined(SPN_AVX2)
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  for (; j + 16 <= n; j += 16) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, _mm256_add_ps(s0, s1));
  r = t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
#elif defined(SPN_NEON)
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
  for (; j + 8 <= n; j += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + j), vld1q_f32(b + j));
    s1 = vfmaq_f32(s1, vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
  }
  const float32x4_t s = vaddq_f32(s0, s1);
#if defined(__aarch64__)
  r = vaddvq_f32(s);
#else
  r = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) + vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
#endif
#elif defined(SPN_WASM)
  v128_t s0 = wasm_f32x4_splat(0.f), s1 = s0;
  for (; j + 8 <= n; j += 8) {
    s0 = wasm_f32x4_add(s0, wasm_f32x4_mul(wasm_v128_load(a + j), wasm_v128_load(b + j)));
    s1 = wasm_f32x4_add(s1, wasm_f32x4_mul(wasm_v128_load(a + j + 4), wasm_v128_load(b + j + 4)));
  }
  const v128_t s = wasm_f32x4_add(s0, s1);
  r = wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3);
#else
  float t[8] = {0.f};
  for (; j + 8 <= n; j += 8)
    for (size_t k = 0; k < 8; ++k) t[k] += a[j + k] * b[j + k];
  for (float x : t) r += x;
#endif
  for (; j < n; ++j) r += a[j] * b[j];
  return r;
}

/// Fused dual dot product: computes (a . z, b . z) in one pass over z, halving vector memory bandwidth in LiveHead.
inline void dot2_f32(const float* a, const float* b, const float* z, size_t n, float* out_a, float* out_b) noexcept {
  size_t j = 0;
  float ra = 0.f, rb = 0.f;
#if defined(SPN_AVX2)
  __m256 sa0 = _mm256_setzero_ps(), sa1 = sa0, sb0 = sa0, sb1 = sa0;
  for (; j + 16 <= n; j += 16) {
    const __m256 z0 = _mm256_loadu_ps(z + j), z1 = _mm256_loadu_ps(z + j + 8);
    sa0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), z0, sa0);
    sa1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), z1, sa1);
    sb0 = _mm256_fmadd_ps(_mm256_loadu_ps(b + j), z0, sb0);
    sb1 = _mm256_fmadd_ps(_mm256_loadu_ps(b + j + 8), z1, sb1);
  }
  alignas(32) float ta[8], tb[8];
  _mm256_store_ps(ta, _mm256_add_ps(sa0, sa1));
  _mm256_store_ps(tb, _mm256_add_ps(sb0, sb1));
  for (int k = 0; k < 8; ++k) { ra += ta[k]; rb += tb[k]; }
#elif defined(SPN_NEON)
  float32x4_t sa0 = vdupq_n_f32(0.f), sa1 = sa0, sb0 = sa0, sb1 = sa0;
  for (; j + 8 <= n; j += 8) {
    const float32x4_t z0 = vld1q_f32(z + j), z1 = vld1q_f32(z + j + 4);
    sa0 = vfmaq_f32(sa0, vld1q_f32(a + j), z0);
    sa1 = vfmaq_f32(sa1, vld1q_f32(a + j + 4), z1);
    sb0 = vfmaq_f32(sb0, vld1q_f32(b + j), z0);
    sb1 = vfmaq_f32(sb1, vld1q_f32(b + j + 4), z1);
  }
  const float32x4_t sa = vaddq_f32(sa0, sa1), sb = vaddq_f32(sb0, sb1);
#if defined(__aarch64__)
  ra = vaddvq_f32(sa);
  rb = vaddvq_f32(sb);
#else
  ra = vgetq_lane_f32(sa, 0) + vgetq_lane_f32(sa, 1) + vgetq_lane_f32(sa, 2) + vgetq_lane_f32(sa, 3);
  rb = vgetq_lane_f32(sb, 0) + vgetq_lane_f32(sb, 1) + vgetq_lane_f32(sb, 2) + vgetq_lane_f32(sb, 3);
#endif
#elif defined(SPN_WASM)
  v128_t sa = wasm_f32x4_splat(0.f), sb = sa;
  for (; j + 4 <= n; j += 4) {
    const v128_t zv = wasm_v128_load(z + j);
    sa = wasm_f32x4_add(sa, wasm_f32x4_mul(wasm_v128_load(a + j), zv));
    sb = wasm_f32x4_add(sb, wasm_f32x4_mul(wasm_v128_load(b + j), zv));
  }
  ra = wasm_f32x4_extract_lane(sa, 0) + wasm_f32x4_extract_lane(sa, 1) + wasm_f32x4_extract_lane(sa, 2) + wasm_f32x4_extract_lane(sa, 3);
  rb = wasm_f32x4_extract_lane(sb, 0) + wasm_f32x4_extract_lane(sb, 1) + wasm_f32x4_extract_lane(sb, 2) + wasm_f32x4_extract_lane(sb, 3);
#endif
  for (; j < n; ++j) { ra += a[j] * z[j]; rb += b[j] * z[j]; }
  *out_a = ra;
  *out_b = rb;
}

/// Fused 4-row float dot product: computes (w0.z, w1.z, w2.z, w3.z) loading z once, bit-identical to 4 dot_f32 calls.
inline void dot4_f32(const float* w0, const float* w1, const float* w2, const float* w3, const float* z, size_t n,
                     float* o0, float* o1, float* o2, float* o3) noexcept {
  size_t j = 0;
  float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
#if defined(SPN_AVX2)
  __m256 a0 = _mm256_setzero_ps(), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
  for (; j + 16 <= n; j += 16) {
    const __m256 z0 = _mm256_loadu_ps(z + j), z1 = _mm256_loadu_ps(z + j + 8);
    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j), z0, a0); b0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + j + 8), z1, b0);
    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j), z0, a1); b1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + j + 8), z1, b1);
    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j), z0, a2); b2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + j + 8), z1, b2);
    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j), z0, a3); b3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + j + 8), z1, b3);
  }
  alignas(32) float t0[8], t1[8], t2[8], t3[8];
  _mm256_store_ps(t0, _mm256_add_ps(a0, b0));
  _mm256_store_ps(t1, _mm256_add_ps(a1, b1));
  _mm256_store_ps(t2, _mm256_add_ps(a2, b2));
  _mm256_store_ps(t3, _mm256_add_ps(a3, b3));
  for (int k = 0; k < 8; ++k) { r0 += t0[k]; r1 += t1[k]; r2 += t2[k]; r3 += t3[k]; }
#elif defined(SPN_NEON)
  float32x4_t a0 = vdupq_n_f32(0.f), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
  for (; j + 8 <= n; j += 8) {
    const float32x4_t z0 = vld1q_f32(z + j), z1 = vld1q_f32(z + j + 4);
    a0 = vfmaq_f32(a0, vld1q_f32(w0 + j), z0); b0 = vfmaq_f32(b0, vld1q_f32(w0 + j + 4), z1);
    a1 = vfmaq_f32(a1, vld1q_f32(w1 + j), z0); b1 = vfmaq_f32(b1, vld1q_f32(w1 + j + 4), z1);
    a2 = vfmaq_f32(a2, vld1q_f32(w2 + j), z0); b2 = vfmaq_f32(b2, vld1q_f32(w2 + j + 4), z1);
    a3 = vfmaq_f32(a3, vld1q_f32(w3 + j), z0); b3 = vfmaq_f32(b3, vld1q_f32(w3 + j + 4), z1);
  }
  const float32x4_t s0 = vaddq_f32(a0, b0), s1 = vaddq_f32(a1, b1), s2 = vaddq_f32(a2, b2), s3 = vaddq_f32(a3, b3);
#if defined(__aarch64__)
  r0 = vaddvq_f32(s0); r1 = vaddvq_f32(s1); r2 = vaddvq_f32(s2); r3 = vaddvq_f32(s3);
#else
  r0 = vgetq_lane_f32(s0, 0) + vgetq_lane_f32(s0, 1) + vgetq_lane_f32(s0, 2) + vgetq_lane_f32(s0, 3);
  r1 = vgetq_lane_f32(s1, 0) + vgetq_lane_f32(s1, 1) + vgetq_lane_f32(s1, 2) + vgetq_lane_f32(s1, 3);
  r2 = vgetq_lane_f32(s2, 0) + vgetq_lane_f32(s2, 1) + vgetq_lane_f32(s2, 2) + vgetq_lane_f32(s2, 3);
  r3 = vgetq_lane_f32(s3, 0) + vgetq_lane_f32(s3, 1) + vgetq_lane_f32(s3, 2) + vgetq_lane_f32(s3, 3);
#endif
#else
  *o0 = dot_f32(w0, z, n);
  *o1 = dot_f32(w1, z, n);
  *o2 = dot_f32(w2, z, n);
  *o3 = dot_f32(w3, z, n);
  return;
#endif
  for (; j < n; ++j) {
    const float zj = z[j];
    r0 += w0[j] * zj; r1 += w1[j] * zj; r2 += w2[j] * zj; r3 += w3[j] * zj;
  }
  *o0 = r0; *o1 = r1; *o2 = r2; *o3 = r3;
}

/// Squared Euclidean distance |a - b|^2 over n floats.
inline float diff_norm2_f32(const float* a, const float* b, size_t n) noexcept {
  size_t j = 0;
  float r = 0.f;
#if defined(SPN_AVX2)
  __m256 s0 = _mm256_setzero_ps(), s1 = s0;
  for (; j + 16 <= n; j += 16) {
    const __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j));
    const __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8));
    s0 = _mm256_fmadd_ps(d0, d0, s0);
    s1 = _mm256_fmadd_ps(d1, d1, s1);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, _mm256_add_ps(s0, s1));
  for (int k = 0; k < 8; ++k) r += t[k];
#elif defined(SPN_NEON)
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
  for (; j + 8 <= n; j += 8) {
    const float32x4_t d0 = vsubq_f32(vld1q_f32(a + j), vld1q_f32(b + j));
    const float32x4_t d1 = vsubq_f32(vld1q_f32(a + j + 4), vld1q_f32(b + j + 4));
    s0 = vfmaq_f32(s0, d0, d0);
    s1 = vfmaq_f32(s1, d1, d1);
  }
  const float32x4_t s = vaddq_f32(s0, s1);
#if defined(__aarch64__)
  r = vaddvq_f32(s);
#else
  r = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) + vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
#endif
#elif defined(SPN_WASM)
  v128_t s = wasm_f32x4_splat(0.f);
  for (; j + 4 <= n; j += 4) {
    const v128_t d = wasm_f32x4_sub(wasm_v128_load(a + j), wasm_v128_load(b + j));
    s = wasm_f32x4_add(s, wasm_f32x4_mul(d, d));
  }
  r = wasm_f32x4_extract_lane(s, 0) + wasm_f32x4_extract_lane(s, 1) + wasm_f32x4_extract_lane(s, 2) + wasm_f32x4_extract_lane(s, 3);
#endif
  for (; j < n; ++j) { const float d = a[j] - b[j]; r += d * d; }
  return r;
}

inline void axpy_f32(float a, const float* x, float* y, size_t n) noexcept {
  size_t j = 0;
#if defined(SPN_AVX2)
  const __m256 v = _mm256_set1_ps(a);
  for (; j + 8 <= n; j += 8) _mm256_storeu_ps(y + j, _mm256_fmadd_ps(v, _mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
#elif defined(SPN_NEON)
  for (; j + 4 <= n; j += 4) vst1q_f32(y + j, vfmaq_n_f32(vld1q_f32(y + j), vld1q_f32(x + j), a));
#elif defined(SPN_WASM)
  const v128_t v = wasm_f32x4_splat(a);
  for (; j + 4 <= n; j += 4) wasm_v128_store(y + j, wasm_f32x4_add(wasm_v128_load(y + j), wasm_f32x4_mul(v, wasm_v128_load(x + j))));
#endif
  for (; j < n; ++j) y[j] += a * x[j];
}

/// Fused 4-vector axpy: y += a0*x0 + a1*x1 + a2*x2 + a3*x3 in exact sequential FMA order with 4x fewer y loads/stores.
inline void axpy4_f32(float a0, const float* x0, float a1, const float* x1, float a2, const float* x2,
                      float a3, const float* x3, float* y, size_t n) noexcept {
  size_t j = 0;
#if defined(SPN_AVX2)
  const __m256 v0 = _mm256_set1_ps(a0), v1 = _mm256_set1_ps(a1), v2 = _mm256_set1_ps(a2), v3 = _mm256_set1_ps(a3);
  for (; j + 8 <= n; j += 8) {
    __m256 acc = _mm256_loadu_ps(y + j);
    acc = _mm256_fmadd_ps(v0, _mm256_loadu_ps(x0 + j), acc);
    acc = _mm256_fmadd_ps(v1, _mm256_loadu_ps(x1 + j), acc);
    acc = _mm256_fmadd_ps(v2, _mm256_loadu_ps(x2 + j), acc);
    acc = _mm256_fmadd_ps(v3, _mm256_loadu_ps(x3 + j), acc);
    _mm256_storeu_ps(y + j, acc);
  }
#elif defined(SPN_NEON)
  for (; j + 4 <= n; j += 4) {
    float32x4_t acc = vld1q_f32(y + j);
    acc = vfmaq_n_f32(acc, vld1q_f32(x0 + j), a0);
    acc = vfmaq_n_f32(acc, vld1q_f32(x1 + j), a1);
    acc = vfmaq_n_f32(acc, vld1q_f32(x2 + j), a2);
    acc = vfmaq_n_f32(acc, vld1q_f32(x3 + j), a3);
    vst1q_f32(y + j, acc);
  }
#endif
  for (; j < n; ++j) y[j] = (((y[j] + a0 * x0[j]) + a1 * x1[j]) + a2 * x2[j]) + a3 * x3[j];
}

inline double dot_f64(const double* a, const double* b, size_t n) noexcept {
  size_t j = 0;
  double r = 0.0;
#if defined(SPN_AVX2)
  __m256d s0 = _mm256_setzero_pd(), s1 = s0;
  for (; j + 8 <= n; j += 8) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + j), _mm256_loadu_pd(b + j), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + j + 4), _mm256_loadu_pd(b + j + 4), s1);
  }
  alignas(32) double t[4];
  _mm256_store_pd(t, _mm256_add_pd(s0, s1));
  r = (t[0] + t[1]) + (t[2] + t[3]);
#elif defined(SPN_NEON) && defined(__aarch64__)
  float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0;
  for (; j + 4 <= n; j += 4) {
    s0 = vfmaq_f64(s0, vld1q_f64(a + j), vld1q_f64(b + j));
    s1 = vfmaq_f64(s1, vld1q_f64(a + j + 2), vld1q_f64(b + j + 2));
  }
  r = vaddvq_f64(vaddq_f64(s0, s1));
#endif
  for (; j < n; ++j) r += a[j] * b[j];
  return r;
}

inline void dot4_f64(const double* w0, const double* w1, const double* w2, const double* w3, const double* z, size_t n,
                     double* o0, double* o1, double* o2, double* o3) noexcept {
  size_t j = 0;
  double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
#if defined(SPN_AVX2)
  __m256d a0 = _mm256_setzero_pd(), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
  for (; j + 8 <= n; j += 8) {
    const __m256d z0 = _mm256_loadu_pd(z + j), z1 = _mm256_loadu_pd(z + j + 4);
    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(w0 + j), z0, a0); b0 = _mm256_fmadd_pd(_mm256_loadu_pd(w0 + j + 4), z1, b0);
    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(w1 + j), z0, a1); b1 = _mm256_fmadd_pd(_mm256_loadu_pd(w1 + j + 4), z1, b1);
    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(w2 + j), z0, a2); b2 = _mm256_fmadd_pd(_mm256_loadu_pd(w2 + j + 4), z1, b2);
    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(w3 + j), z0, a3); b3 = _mm256_fmadd_pd(_mm256_loadu_pd(w3 + j + 4), z1, b3);
  }
  alignas(32) double t0[4], t1[4], t2[4], t3[4];
  _mm256_store_pd(t0, _mm256_add_pd(a0, b0));
  _mm256_store_pd(t1, _mm256_add_pd(a1, b1));
  _mm256_store_pd(t2, _mm256_add_pd(a2, b2));
  _mm256_store_pd(t3, _mm256_add_pd(a3, b3));
  r0 = (t0[0] + t0[1]) + (t0[2] + t0[3]);
  r1 = (t1[0] + t1[1]) + (t1[2] + t1[3]);
  r2 = (t2[0] + t2[1]) + (t2[2] + t2[3]);
  r3 = (t3[0] + t3[1]) + (t3[2] + t3[3]);
#elif defined(SPN_NEON) && defined(__aarch64__)
  float64x2_t a0 = vdupq_n_f64(0.0), b0 = a0, a1 = a0, b1 = a0, a2 = a0, b2 = a0, a3 = a0, b3 = a0;
  for (; j + 4 <= n; j += 4) {
    const float64x2_t z0 = vld1q_f64(z + j), z1 = vld1q_f64(z + j + 2);
    a0 = vfmaq_f64(a0, vld1q_f64(w0 + j), z0); b0 = vfmaq_f64(b0, vld1q_f64(w0 + j + 2), z1);
    a1 = vfmaq_f64(a1, vld1q_f64(w1 + j), z0); b1 = vfmaq_f64(b1, vld1q_f64(w1 + j + 2), z1);
    a2 = vfmaq_f64(a2, vld1q_f64(w2 + j), z0); b2 = vfmaq_f64(b2, vld1q_f64(w2 + j + 2), z1);
    a3 = vfmaq_f64(a3, vld1q_f64(w3 + j), z0); b3 = vfmaq_f64(b3, vld1q_f64(w3 + j + 2), z1);
  }
  r0 = vaddvq_f64(vaddq_f64(a0, b0));
  r1 = vaddvq_f64(vaddq_f64(a1, b1));
  r2 = vaddvq_f64(vaddq_f64(a2, b2));
  r3 = vaddvq_f64(vaddq_f64(a3, b3));
#endif
  for (; j < n; ++j) {
    const double zj = z[j];
    r0 += w0[j] * zj; r1 += w1[j] * zj; r2 += w2[j] * zj; r3 += w3[j] * zj;
  }
  *o0 = r0; *o1 = r1; *o2 = r2; *o3 = r3;
}

inline void axpy_f64(double a, const double* x, double* y, size_t n) noexcept {
  size_t j = 0;
#if defined(SPN_AVX2)
  const __m256d v = _mm256_set1_pd(a);
  for (; j + 4 <= n; j += 4) _mm256_storeu_pd(y + j, _mm256_fmadd_pd(v, _mm256_loadu_pd(x + j), _mm256_loadu_pd(y + j)));
#elif defined(SPN_NEON) && defined(__aarch64__)
  const float64x2_t v = vdupq_n_f64(a);
  for (; j + 2 <= n; j += 2) vst1q_f64(y + j, vfmaq_f64(vld1q_f64(y + j), vld1q_f64(x + j), v));
#endif
  for (; j < n; ++j) y[j] += a * x[j];
}

inline void axpy4_f64(double a0, const double* x0, double a1, const double* x1, double a2, const double* x2,
                      double a3, const double* x3, double* y, size_t n) noexcept {
  size_t j = 0;
#if defined(SPN_AVX2)
  const __m256d v0 = _mm256_set1_pd(a0), v1 = _mm256_set1_pd(a1), v2 = _mm256_set1_pd(a2), v3 = _mm256_set1_pd(a3);
  for (; j + 4 <= n; j += 4) {
    __m256d acc = _mm256_loadu_pd(y + j);
    acc = _mm256_fmadd_pd(v0, _mm256_loadu_pd(x0 + j), acc);
    acc = _mm256_fmadd_pd(v1, _mm256_loadu_pd(x1 + j), acc);
    acc = _mm256_fmadd_pd(v2, _mm256_loadu_pd(x2 + j), acc);
    acc = _mm256_fmadd_pd(v3, _mm256_loadu_pd(x3 + j), acc);
    _mm256_storeu_pd(y + j, acc);
  }
#elif defined(SPN_NEON) && defined(__aarch64__)
  const float64x2_t v0 = vdupq_n_f64(a0), v1 = vdupq_n_f64(a1), v2 = vdupq_n_f64(a2), v3 = vdupq_n_f64(a3);
  for (; j + 2 <= n; j += 2) {
    float64x2_t acc = vld1q_f64(y + j);
    acc = vfmaq_f64(acc, vld1q_f64(x0 + j), v0);
    acc = vfmaq_f64(acc, vld1q_f64(x1 + j), v1);
    acc = vfmaq_f64(acc, vld1q_f64(x2 + j), v2);
    acc = vfmaq_f64(acc, vld1q_f64(x3 + j), v3);
    vst1q_f64(y + j, acc);
  }
#endif
  for (; j < n; ++j) y[j] = (((y[j] + a0 * x0[j]) + a1 * x1[j]) + a2 * x2[j]) + a3 * x3[j];
}
/// y += a * x for int8 x.
inline void axpy_i8(float a, const int8_t* x, float* y, size_t n) noexcept {
  size_t j = 0;
#if defined(SPN_AVX2)
  const __m256 v = _mm256_set1_ps(a);
  for (; j + 8 <= n; j += 8) {
    const __m256 q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + j))));
    _mm256_storeu_ps(y + j, _mm256_fmadd_ps(v, q, _mm256_loadu_ps(y + j)));
  }
#elif defined(SPN_NEON)
  for (; j + 8 <= n; j += 8) {
    const int16x8_t q = vmovl_s8(vld1_s8(x + j));
    vst1q_f32(y + j, vfmaq_n_f32(vld1q_f32(y + j), vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))), a));
    vst1q_f32(y + j + 4, vfmaq_n_f32(vld1q_f32(y + j + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))), a));
  }
#endif
  for (; j < n; ++j) y[j] += a * float(x[j]);
}

namespace detail {
/// exp(x) to about 1e-7 relative, for x clamped to [-87, 80].
inline float exp_fast(float x) noexcept {
  x = std::min(std::max(x, -87.f), 80.f);
  const float y = x * 1.44269504f;
  const int32_t i = int32_t(y < 0.f ? y - 0.5f : y + 0.5f);
  const float k = float(i), r = (x - k * 0.693145752f) - k * 1.42860677e-6f;
  const float p = 1.f + r * (1.f + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f)))));
  const uint32_t e = uint32_t(i + 127) << 23;
  float s;
  std::memcpy(&s, &e, 4);
  return p * s;
}
/// out[i] = exp((l[i] - mx) * gain); returns the sum. `out` may be `l`.
inline double exp_all(const float* l, size_t k, float mx, float gain, float* out) noexcept {
  double sum = 0;
  size_t done = 0;
#if defined(SPN_AVX2)
  done = k - k % 8;
  const auto c = [](float v) { return _mm256_set1_ps(v); };
  __m256 total = _mm256_setzero_ps();
  for (size_t i = 0; i < done; i += 8) {
    const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(l + i), c(mx)), c(gain)), c(-87.f)), c(80.f));
    const __m256i n = _mm256_cvtps_epi32(_mm256_mul_ps(x, c(1.44269504f)));
    const __m256 f = _mm256_cvtepi32_ps(n), r = _mm256_fnmadd_ps(f, c(1.42860677e-6f), _mm256_fnmadd_ps(f, c(0.693145752f), x));
    __m256 p = c(0.00138888889f);
    for (float q : {0.00833333333f, 0.0416666667f, 0.166666667f, 0.5f, 1.f, 1.f}) p = _mm256_fmadd_ps(p, r, c(q));
    p = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(127)), 23)));
    _mm256_storeu_ps(out + i, p);
    total = _mm256_add_ps(total, p);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, total);
  for (float v : t) sum += double(v);
#elif defined(SPN_NEON) && defined(__aarch64__)
  done = k - k % 4;
  const float32x4_t vmx = vdupq_n_f32(mx), vgain = vdupq_n_f32(gain);
  const float32x4_t vlo = vdupq_n_f32(-87.f), vhi = vdupq_n_f32(80.f);
  const float32x4_t vlog2e = vdupq_n_f32(1.44269504f);
  const float32x4_t vln2_hi = vdupq_n_f32(0.693145752f), vln2_lo = vdupq_n_f32(1.42860677e-6f);
  float32x4_t total = vdupq_n_f32(0.f);
  for (size_t i = 0; i < done; i += 4) {
    const float32x4_t x = vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(l + i), vmx), vgain), vlo), vhi);
    const int32x4_t n = vcvtnq_s32_f32(vmulq_f32(x, vlog2e));
    const float32x4_t f = vcvtq_f32_s32(n);
    const float32x4_t r = vfmsq_f32(vfmsq_f32(x, f, vln2_hi), f, vln2_lo);
    float32x4_t p = vdupq_n_f32(0.00138888889f);
    for (float q : {0.00833333333f, 0.0416666667f, 0.166666667f, 0.5f, 1.f, 1.f}) p = vfmaq_f32(vdupq_n_f32(q), p, r);
    const float32x4_t scale = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23));
    p = vmulq_f32(p, scale);
    vst1q_f32(out + i, p);
    total = vaddq_f32(total, p);
  }
  float t[4];
  vst1q_f32(t, total);
  for (float v : t) sum += double(v);
#endif
  for (size_t i = done; i < k; ++i) { out[i] = exp_fast((l[i] - mx) * gain); sum += double(out[i]); }
  return sum;
}
}  // namespace detail

}  // namespace spinarc
