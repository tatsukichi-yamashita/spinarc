// Spinarc v1.0 scanner: UTF-8 -> normalised code points -> hashed features + causal discourse decay events.
// No heap, no locale, no input-length limit.
//
// Features of one maximal run (all hashed with the constants below; changing any of them needs a new kScannerId):
//   LETTER run : character 1..4-grams with run boundaries (^, $), emitted in chronological sub-token reading order;
//                zero-dictionary script-run sub-tokens (Latin, Han with single-hiragana okurigana bridge, Hiragana,
//                Katakana, Hangul) with sub-token boundary bigrams when a LETTER run mixes scripts
//   DIGIT run  : exact digits, digit count, "a number"
//   MARK       : the mark itself (one code point per run)
//   every token: bigram with the previous token, skip-bigram with the token before that
//
// Causal discourse decay events (Q8 fixed-point, 256 = 1.0):
//   Per lexical token step         : kDecayTokenQ8    = 248 (0.96875)
//   Soft clause pause (, : - 、)   : kDecayClauseQ8   = 192 (0.75000)
//   Sentence / turn break (. ! 。) : kDecaySentenceQ8 = 112 (0.43750)
//   Forward override / retraction  : kDecayRetractQ8  =  36 (0.140625)
#pragma once
#include <algorithm>
#include "format.hpp"

namespace spinarc {

constexpr uint32_t kScannerId = 0x0103;

enum : uint32_t {
  kBasisWords = 1u,
  kBasisPairs = 2u,
  kBasisSubwords = 4u,
  kBasisNoSubwords = kBasisWords | kBasisPairs,
  kBasisAll = kBasisWords | kBasisPairs | kBasisSubwords,
};

constexpr uint16_t kDecayNoneQ8     = 256;
constexpr uint16_t kDecayTokenQ8    = 248;
constexpr uint16_t kDecayClauseQ8   = 192;
constexpr uint16_t kDecaySentenceQ8 = 112;
constexpr uint16_t kDecayRetractQ8  = 36;

namespace detail {

#include "unicode_tables.inc"

/// Decodes one code point; malformed input yields U+FFFD and always advances.
inline uint32_t decode_utf8(const uint8_t* s, size_t n, size_t& i) noexcept {
  const uint32_t c = s[i++];
  if (c < 0x80) return c;
  const uint32_t extra = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC2 ? 1 : 0;
  if (extra == 0 || c > 0xF4 || extra > n - i) return 0xFFFD;
  uint32_t v = c & (0x3Fu >> extra);
  for (uint32_t k = 0; k < extra; ++k) {
    if ((s[i + k] & 0xC0u) != 0x80u) return 0xFFFD;
    v = v << 6 | (s[i + k] & 0x3Fu);
  }
  if ((extra == 2 && v < 0x800) || (extra == 3 && (v < 0x10000 || v > 0x10FFFF)) || v - 0xD800u < 0x800u) return 0xFFFD;
  i += extra;
  return v;
}

/// Characters that must not split or change a word: joiners, soft hyphen, bidi controls, variation selectors, tatweel.
inline bool ignorable(uint32_t c) noexcept {
  if (c < 0xAD) return false;
  return c == 0xAD || c == 0x640 || c == 0x61C || c - 0x200Bu <= 4u || c - 0x202Au <= 4u || c - 0x2060u <= 0xFu ||
         c - 0xFE00u <= 0xFu || c == 0xFEFF || c - 0xE0100u <= 0xEFu;
}

inline uint32_t fold(uint32_t c) noexcept {
  if (c < 0x80) return c - 'A' < 26u ? c + 32 : c;
  if (c - 0x2E80u < 0x7680u || c - 0xAC00u < 0x2C00u) return c;  // CJK, kana, Hangul: nothing to fold
  if (c - 0xFF01u < 0x5Eu) {                                    // full-width ASCII
    c -= 0xFEE0;
    return c - 'A' < 26u ? c + 32 : c;
  }
  size_t lo = 0, hi = sizeof(kFoldRuns) / sizeof(kFoldRuns[0]);
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (kFoldRuns[mid].last < c) lo = mid + 1; else hi = mid;
  }
  if (lo == sizeof(kFoldRuns) / sizeof(kFoldRuns[0]) || c < kFoldRuns[lo].first) return c;
  return (c - kFoldRuns[lo].first) % kFoldRuns[lo].stride == 0 ? uint32_t(int32_t(c) + kFoldRuns[lo].delta) : c;
}

/// Canonical composition of (base, mark); 0 if there is none. Covers Latin/Greek/Cyrillic, kana voicing and Hangul.
inline uint32_t compose(uint32_t a, uint32_t m) noexcept {
  if (a - 0x1100u < 19u && m - 0x1161u < 21u) return 0xAC00 + ((a - 0x1100) * 21 + (m - 0x1161)) * 28;
  if (a - 0xAC00u < 11172u && (a - 0xAC00) % 28 == 0 && m - 0x11A8u < 27u) return a + (m - 0x11A7);
  if (!((m - 0x300u) < 0x70u || m == 0x3099 || m == 0x309A) || a > 0xFFFF) return 0;
  if (a == 'i' && m == 0x307) return 'i';  // I + dot above: the base is folded before the mark arrives
  const uint32_t want = m << 16 | a;
  size_t lo = 0, hi = sizeof(kCompPairs) / sizeof(kCompPairs[0]);
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if ((uint32_t(kCompPairs[mid].mark) << 16 | kCompPairs[mid].base) < want) lo = mid + 1; else hi = mid;
  }
  if (lo == sizeof(kCompPairs) / sizeof(kCompPairs[0])) return 0;
  return (uint32_t(kCompPairs[lo].mark) << 16 | kCompPairs[lo].base) == want ? kCompPairs[lo].composed : 0;
}
inline bool may_compose(uint32_t m) noexcept { return m - 0x300u < 0x70u || m - 0x3099u < 2u || m - 0x1161u < 0x62u; }

enum Class : uint8_t { kSpace, kMark, kDigit, kLetter };

/// Value of a kDigit code point. Devanagari digits start at U+0966; ASCII and both Arabic blocks start at a multiple of 16.
inline uint32_t digit_value(uint32_t c) noexcept { return c - 0x966u < 10u ? c - 0x966u : c & 0xFu; }

/// Four classes only. Anything unknown is a LETTER, so scripts we never looked at still produce n-grams.
inline Class classify(uint32_t c) noexcept {
  if (c < 0x80) return c - 'a' < 26u ? kLetter : c - '0' < 10u ? kDigit : c <= 32 || c == 127 ? kSpace : kMark;
  if (c == 0x85 || c == 0xA0 || c == 0x3000 || c == 0x1680 || c - 0x2000u <= 0xAu || c - 0x2028u <= 1u || c == 0x202F || c == 0x205F) return kSpace;
  if (c - 0xA1u <= 0x1Eu && c != 0xAA && c != 0xB5 && c != 0xBA) return kMark;
  if (c == 0xD7 || c == 0xF7 || c - 0x2010u < 0x60u || c - 0x20A0u < 0x30u || c - 0x2190u < 0xA70u) return kMark;
  if ((c - 0x3001u <= 0x1Fu && c - 0x3005u > 2u) || c == 0x30FB || c - 0xFF00u < 0x10u || c - 0xFF1Au < 7u || c - 0xFF3Bu < 6u || c - 0xFF5Bu < 5u) return kMark;
  if (c - 0x660u < 10u || c - 0x6F0u < 10u || c - 0x966u < 10u) return kDigit;
  if (c - 0x1F000u < 0xB00u) return kMark;  // emoji
  return kLetter;
}

enum Script : uint8_t { kOtherLetter = 0, kLatin = 1, kHan = 2, kHiragana = 3, kKatakana = 4, kHangul = 5 };

/// Script family inside a LETTER run: splits space-free mixed-script utterances (e.g. Japanese Kanji/Katakana/Hiragana/Latin)
/// into lexical sub-tokens while keeping pure single-script words intact as one token.
inline Script script_of(uint32_t c) noexcept {
  if (c < 0x250 || (c >= 0x1E00 && c < 0x2000)) return kLatin;
  if (c - 0x3041u < 0x5Fu) return kHiragana;
  if ((c - 0x30A1u < 0x5Fu) || c == 0x30FC) return kKatakana;
  if ((c >= 0x4E00 && c < 0xA000) || (c >= 0x3400 && c < 0x4DC0) || c == 0x3005 || c == 0x3006 ||
      c == 0x3007 || (c >= 0xF900 && c < 0xFB00) || (c >= 0x20000 && c < 0x32000))
    return kHan;
  if ((c >= 0xAC00 && c < 0xD7A4) || (c >= 0x1100 && c < 0x1200) || (c >= 0x3130 && c < 0x3190)) return kHangul;
  return kOtherLetter;
}

/// Common single-hiragana case particles that separate arguments rather than bridging compound verbs.
inline bool ja_case_particle(uint32_t c) noexcept {
  switch (c) {
    case 0x3092: case 0x304C: case 0x306B: case 0x306F: case 0x306E:
    case 0x3067: case 0x3068: case 0x3082: case 0x3078: case 0x3084: case 0x304B:
      return true;
    default:
      return false;
  }
}

/// Packs up to 10 lowercase ASCII letters into a uint64_t (0 if longer than 10 or non-ASCII).
inline uint64_t pack_ascii10(const uint32_t* cp, size_t n) noexcept {
  if (n == 0 || n > 10) return 0;
  uint64_t v = 0;
  for (size_t i = 0; i < n; ++i) {
    if (cp[i] - 'a' >= 26u) return 0;
    v = (v << 6) | uint64_t(cp[i] - 'a' + 1);
  }
  return v;
}

constexpr uint64_t lit_ascii10(const char* s) noexcept {
  uint64_t v = 0;
  for (size_t i = 0; s[i]; ++i) v = (v << 6) | uint64_t(uint8_t(s[i]) - 'a' + 1);
  return v;
}

struct FillHash128 {
  uint64_t slots[128] = {0};
  bool collision_free = true;
};
constexpr uint64_t kFillMul = 0xb4b2808a34080ccdull;
constexpr FillHash128 make_fill_hash128() noexcept {
  constexpr uint64_t kFill[] = {
    lit_ascii10("a"), lit_ascii10("an"), lit_ascii10("the"), lit_ascii10("to"), lit_ascii10("of"),
    lit_ascii10("in"), lit_ascii10("on"), lit_ascii10("at"), lit_ascii10("by"), lit_ascii10("for"),
    lit_ascii10("from"), lit_ascii10("into"), lit_ascii10("with"), lit_ascii10("and"), lit_ascii10("or"),
    lit_ascii10("but"), lit_ascii10("so"), lit_ascii10("then"), lit_ascii10("please"), lit_ascii10("pls"),
    lit_ascii10("thanks"), lit_ascii10("thank"), lit_ascii10("thx"), lit_ascii10("you"), lit_ascii10("your"),
    lit_ascii10("much"), lit_ascii10("very"), lit_ascii10("ok"), lit_ascii10("okay"), lit_ascii10("yes"),
    lit_ascii10("yeah"), lit_ascii10("no"), lit_ascii10("nope"), lit_ascii10("hey"), lit_ascii10("hi"),
    lit_ascii10("hello"), lit_ascii10("sorry"), lit_ascii10("wait"), lit_ascii10("actually"),
    lit_ascii10("nevermind"), lit_ascii10("mind"), lit_ascii10("that"), lit_ascii10("this"), lit_ascii10("it"),
    lit_ascii10("me"), lit_ascii10("my"), lit_ascii10("i"),
  };
  FillHash128 t{};
  for (uint64_t x : kFill) {
    const uint32_t idx = uint32_t((x * kFillMul) >> 57);
    if (x == 0 || t.slots[idx] != 0) t.collision_free = false;
    t.slots[idx] = x;
  }
  return t;
}
constexpr FillHash128 kFillTable = make_fill_hash128();
static_assert(kFillTable.collision_free, "kFillTable 1-probe perfect hash must be collision-free");

/// Polite sign-offs, function words, and discourse pivots that carry no standalone tool intent on their own.
inline bool non_content_latin(uint64_t w) noexcept {
  return w != 0 && kFillTable.slots[(w * kFillMul) >> 57] == w;
}

/// Japanese polite closings and pure hiragana particles/auxiliaries that must not decay a preceding request.
inline bool non_content_ja(const uint32_t* cp, size_t n, Script sc) noexcept {
  if (sc == kHiragana) {
    // Pure hiragana runs (particles, polite endings like ください / ございます / よろしく / ありがとう / やっぱり)
    if (n <= 2) return true;
    // Match common polite closing stems: よろしく, ありがとう, ございま, おねがい, ください, いたしま, やっぱり
    const auto starts = [&](std::initializer_list<uint32_t> p) {
      if (n < p.size()) return false;
      size_t k = 0;
      for (uint32_t c : p) if (cp[k++] != c) return false;
      return true;
    };
    if (starts({0x3088, 0x308D, 0x3057}) || starts({0x3042, 0x308A, 0x304C, 0x3068}) ||
        starts({0x3054, 0x3056, 0x3044}) || starts({0x304A, 0x306D, 0x304C, 0x3044}) ||
        starts({0x304F, 0x3060, 0x3055}) || starts({0x3044, 0x305F, 0x3057}) ||
        starts({0x307E, 0x3059}) || starts({0x3067, 0x3059}) ||
        starts({0x3084, 0x3063, 0x3071}) || starts({0x3067, 0x306F, 0x306A, 0x304F}) ||
        starts({0x3058, 0x3083, 0x306A, 0x304F}))
      return true;
    return false;
  }
  if (sc == kHan) {
    // Japanese polite closing kanji: 願 (お願い), 致 (致し), 下さい / 頂 / 戴
    bool all_ja_polite = true;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t c = cp[i];
      if (!(c == 0x9858 || c == 0x81F4 || c == 0x4E0B || c == 0x9802 || c == 0x6234 ||
            c == 0x304A || c == 0x3054)) {
        all_ja_polite = false;
        break;
      }
    }
    if (all_ja_polite) return true;
    // Chinese polite closing runs: 谢谢 / 謝謝 (+ 您/你), 拜托了, 麻烦了, 辛苦了
    if ((n == 2 || n == 3) &&
        ((cp[0] == 0x8C22 && cp[1] == 0x8C22) || (cp[0] == 0x8B1D && cp[1] == 0x8B1D)) &&
        (n == 2 || cp[2] == 0x60A8 || cp[2] == 0x4F60))
      return true;
    if (n == 3 && cp[2] == 0x4E86 &&
        ((cp[0] == 0x62DC && cp[1] == 0x6258) || (cp[0] == 0x9EBB && cp[1] == 0x70E6) ||
         (cp[0] == 0x8F9B && cp[1] == 0x82E6)))
      return true;
  }
  return false;
}

/// Checks if a forward-override / retraction pivot starts at cp[at..end) in Japanese hiragana; returns matched length or 0.
/// Only forward-override patterns (`[cancelled A] -> PIVOT -> [intended B]`) are matched:
///   やっぱり (4), やっぱ (3), ではなく (4), じゃなくて (5), じゃなく (4), やめて (3).
inline size_t ja_retract_len(const uint32_t* cp, size_t at, size_t end) noexcept {
  const size_t rem = end - at;
  if (rem < 3) return 0;
  const uint32_t c0 = cp[at], c1 = cp[at + 1], c2 = cp[at + 2];
  if (c0 == 0x3084 && c1 == 0x3063 && c2 == 0x3071) return (rem >= 4 && cp[at + 3] == 0x308A) ? 4 : 3;  // やっぱり / やっぱ
  if (rem >= 4 && c0 == 0x3067 && c1 == 0x306F && c2 == 0x306A && cp[at + 3] == 0x304F) return 4;        // ではなく
  if (rem >= 4 && c0 == 0x3058 && c1 == 0x3083 && c2 == 0x306A && cp[at + 3] == 0x304F)                  // じゃなくて / じゃなく
    return (rem >= 5 && cp[at + 4] == 0x3066) ? 5 : 4;
  if (c0 == 0x3084 && c1 == 0x3081 && c2 == 0x3066) return 3;                                            // やめて
  return 0;
}

/// Checks if a forward-override / retraction pivot starts at cp[at..end) in Chinese Han text; returns matched length or 0.
/// Matches unambiguous Chinese self-corrections (`不对`/`不對`, `算了`, `不用了`, `说错了`/`說錯了`, `搞错了`/`搞錯了`, `等一下`).
inline size_t zh_retract_len(const uint32_t* cp, size_t at, size_t end) noexcept {
  const size_t rem = end - at;
  if (rem < 2) return 0;
  const uint32_t c0 = cp[at], c1 = cp[at + 1];
  if (c0 == 0x4E0D && (c1 == 0x5BF9 || c1 == 0x5B0D)) return 2;                                          // 不对 / 不對
  if (c0 == 0x7B97 && c1 == 0x4E86) return 2;                                                            // 算了
  if (rem >= 3) {
    const uint32_t c2 = cp[at + 2];
    if (c0 == 0x4E0D && c1 == 0x7528 && c2 == 0x4E86) return 3;                                          // 不用了
    if ((c0 == 0x8BF4 || c0 == 0x8AAA || c0 == 0x641E) && (c1 == 0x9519 || c1 == 0x932F) && c2 == 0x4E86)
      return 3;                                                                                          // 说错了 / 搞错了
    if (c0 == 0x7B49 && c1 == 0x4E00 && c2 == 0x4E0B) return 3;                                          // 等一下
  }
  return 0;
}

/// Punctuation boundary decay: sentence/turn breaks vs soft clause breaks.
inline uint16_t mark_decay_q8(uint32_t c) noexcept {
  if (c == '.' || c == '!' || c == '?' || c == ';' || c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0xFF1B)
    return kDecaySentenceQ8;
  if (c == ',' || c == ':' || c == '-' || c == 0x3001 || c == 0xFF0C || c == 0xFF1A || c == 0x2013 || c == 0x2014)
    return kDecayClauseQ8;
  return kDecayNoneQ8;
}

}  // namespace detail

/// Streaming scanner.
///   `run(text, len, sink)` calls `sink(uint64_t key)` once per feature.
///   `run_causal(text, len, feat_sink, step_sink)` additionally calls `step_sink(uint16_t decay_q8, bool is_content)`
///   in exact chronological reading order.
class Scanner {
 public:
  static constexpr size_t kWindow = 1024;
  static constexpr size_t kMaxNgram = 4;

  template <class Sink>
  void run(const char* text, size_t len, Sink&& sink) noexcept {
    run_causal(text, len, sink, [](uint16_t, bool) noexcept {});
  }

  template <uint32_t kBasis = kBasisAll, class FeatSink, class StepSink>
  void run_causal(const char* text, size_t len, FeatSink&& sink, StepSink&& step) noexcept {
    const auto* s = reinterpret_cast<const uint8_t*>(text);
    prev_ = kStart;
    prev2_ = kStart2;
    prev_latin_ = 0;
    first_ = true;
    size_t i = 0, n = 0;
    for (;;) {
      while (n <= kWindow && i < len) {
        const uint32_t raw = detail::decode_utf8(s, len, i);
        if (raw == '\n' || raw == '\r') {
          if (n > 0 && cp_[n - 1] != '\n') cp_[n++] = '\n';
          continue;
        }
        push(raw, n);
      }
      const bool last = n <= kWindow;
      size_t end = n;
      if (!last) {
        size_t b = kWindow - 1;
        const auto c = cp_[b] == '\n' ? detail::kSpace : detail::classify(cp_[b]);
        if (c == detail::kLetter || c == detail::kDigit || c == detail::kMark)
          while (b > 0 && same_token(b)) --b;
        end = b > 0 ? b : kWindow;
      }
      emit<kBasis>(end, sink, step);
      if (last) break;
      n -= end;
      std::memmove(cp_, cp_ + end, n * sizeof(uint32_t));
    }
    if constexpr ((kBasis & kBasisPairs) != 0) sink(finish(mix(mix(kBigram, prev_), kEnd)));
  }

  /// Normalised code points of a short text (for tests and tools). Returns the count, at most kWindow.
  size_t normalize(const char* text, size_t len, uint32_t* out) noexcept {
    size_t i = 0, n = 0;
    while (n <= kWindow && i < len) push(detail::decode_utf8(reinterpret_cast<const uint8_t*>(text), len, i), n);
    n = std::min(n, kWindow);
    std::memcpy(out, cp_, n * sizeof(uint32_t));
    return n;
  }

 private:
  static constexpr uint64_t kStart = 0x5E17, kStart2 = 0x5E18, kEnd = 0xE05;
  static constexpr uint64_t kNgram = 0xC4A5, kWord = 0x30D5, kDigits = 0xD161, kDigitCount = 0xD162, kNumber = 0xD163;
  static constexpr uint64_t kMarkSeed = 0x4D4B, kBigram = 0xB16A, kSkip = 0x5B16;
  static constexpr uint32_t kOpen = 2, kClose = 3;

  void push(uint32_t c, size_t& n) noexcept {
    if (detail::ignorable(c)) return;
    if (c - 0xFF61u < 63u) c = detail::kHalfKana[c - 0xFF61u];
    if (n > 0 && detail::may_compose(c)) {
      if (const uint32_t j = detail::compose(cp_[n - 1], c)) {
        cp_[n - 1] = detail::fold(j);
        return;
      }
    }
    cp_[n++] = detail::fold(c);
  }

  bool same_token(size_t b) const noexcept {
    if (cp_[b] == '\n' || cp_[b - 1] == '\n') return false;
    const auto c = detail::classify(cp_[b]), p = detail::classify(cp_[b - 1]);
    if (c == detail::kLetter) return p == detail::kLetter;
    const bool sep = cp_[b] == '.' || cp_[b] == ',', psep = cp_[b - 1] == '.' || cp_[b - 1] == ',';
    if (c == detail::kDigit) return p == detail::kDigit || psep;
    return sep && p == detail::kDigit;
  }

  template <uint32_t kBasis, class Sink>
  void advance_token(uint64_t word, Sink&& sink) noexcept {
    if constexpr ((kBasis & kBasisPairs) != 0) {
      sink(finish(mix(mix(kBigram, prev_), word)));
      if (!first_) sink(finish(mix(mix(kSkip, prev2_), word)));
    }
    first_ = false;
    prev2_ = prev_;
    prev_ = word;
  }

  template <uint32_t kBasis, class FeatSink, class StepSink>
  void emit(size_t n, FeatSink&& sink, StepSink&& step) noexcept {
    using detail::lit_ascii10;
    size_t p = 0;
    while (p < n) {
      if (cp_[p] == '\n') {
        prev_latin_ = 0;
        step(kDecaySentenceQ8, false);
        ++p;
        continue;
      }
      const auto c = detail::classify(cp_[p]);
      if (c == detail::kSpace) { ++p; continue; }
      size_t q = p + 1;
      if (c == detail::kLetter) {
        while (q < n && cp_[q] != '\n' && detail::classify(cp_[q]) == detail::kLetter) ++q;
        const size_t L = q - p;
        auto at = [&](size_t k) { return k == 0 ? kOpen : k == L + 1 ? kClose : cp_[p + k - 1]; };
        auto emit_ngram_at = [&](size_t k_idx) {
          uint64_t h = mix(kNgram, at(k_idx));
          if (k_idx != 0 && k_idx != L + 1) sink(finish(h));
          for (size_t b_idx = k_idx + 1; b_idx < k_idx + kMaxNgram && b_idx < L + 2; ++b_idx) {
            h = mix(h, at(b_idx));
            sink(finish(h));
          }
        };

        size_t a = p;
        while (a < q) {
          const detail::Script sc = detail::script_of(cp_[a]);
          size_t b = a + 1;
          while (b < q && detail::script_of(cp_[b]) == sc) ++b;
          if (sc == detail::kHan) {
            while (b + 1 < q && detail::script_of(cp_[b]) == detail::kHiragana &&
                   !detail::ja_case_particle(cp_[b]) && detail::script_of(cp_[b + 1]) == detail::kHan) {
              b += 2;
              while (b < q && detail::script_of(cp_[b]) == detail::kHan) ++b;
            }
          }

          // Emit run-open n-grams with the first sub-token, and character 1..4-grams in chronological order,
          // firing Japanese retraction pivots right at their end offset even inside space-free Hiragana runs!
          if constexpr ((kBasis & kBasisSubwords) != 0) {
            if (a == p) emit_ngram_at(0);
          }
          size_t pivot_end = 0;
          for (size_t pos = a; pos < b; ++pos) {
            if constexpr ((kBasis & kBasisSubwords) != 0) emit_ngram_at(pos - p + 1);
            if (pos >= pivot_end) {
              if (sc == detail::kHiragana) {
                if (const size_t plen = detail::ja_retract_len(cp_, pos, b)) pivot_end = pos + plen;
              } else if (sc == detail::kHan) {
                if (const size_t plen = detail::zh_retract_len(cp_, pos, b)) pivot_end = pos + plen;
              }
            }
            if (pivot_end && pos + 1 == pivot_end) {
              step(kDecayRetractQ8, false);
              pivot_end = 0;
            }
          }

          if constexpr ((kBasis & kBasisSubwords) != 0) {
            if (!(a == p && b == q) && (b - a) >= 2) {
              sink(finish(mix(mix(kNgram, kOpen), cp_[a])));
              sink(finish(mix(mix(kNgram, cp_[b - 1]), kClose)));
            }
          }
          uint64_t word = kWord;
          for (size_t k = a; k < b; ++k) word = mix(word, cp_[k]);
          if constexpr ((kBasis & kBasisWords) != 0) sink(finish(word));
          advance_token<kBasis>(word, sink);

          // Classify lexical step & forward-override English pivots
          uint16_t d_q8 = kDecayTokenQ8;
          bool is_content = true;
          if (sc == detail::kLatin) {
            const uint64_t lw = detail::pack_ascii10(cp_ + a, b - a);
            if (lw == lit_ascii10("actually") || lw == lit_ascii10("nevermind") ||
                (prev_latin_ == lit_ascii10("never") && lw == lit_ascii10("mind")) ||
                (prev_latin_ == lit_ascii10("wait") && lw == lit_ascii10("no")) ||
                (prev_latin_ == lit_ascii10("scratch") && lw == lit_ascii10("that")) ||
                (prev_latin_ == lit_ascii10("forget") && lw == lit_ascii10("that"))) {
              d_q8 = kDecayRetractQ8;
              is_content = false;
            } else if (detail::non_content_latin(lw)) {
              is_content = false;
            }
            prev_latin_ = lw;
          } else {
            prev_latin_ = 0;
            if (detail::non_content_ja(cp_ + a, b - a, sc)) is_content = false;
          }
          step(d_q8, is_content);
          a = b;
        }
      } else if (c == detail::kDigit) {
        while (q < n && cp_[q] != '\n' &&
               (detail::classify(cp_[q]) == detail::kDigit ||
                ((cp_[q] == '.' || cp_[q] == ',') && q + 1 < n && cp_[q + 1] != '\n' && detail::classify(cp_[q + 1]) == detail::kDigit)))
          ++q;
        uint64_t exact = kDigits, count = 0;
        for (size_t k = p; k < q; ++k) {
          if (detail::classify(cp_[k]) == detail::kDigit) { ++count; exact = mix(exact, 0x30u + detail::digit_value(cp_[k])); }
          else if (cp_[k] == '.') exact = mix(exact, '.');
        }
        if constexpr ((kBasis & kBasisWords) != 0) {
          sink(finish(exact));
          sink(finish(mix(kDigitCount, count)));
          sink(finish(kNumber));
        }
        advance_token<kBasis>(kNumber, sink);
        prev_latin_ = 0;
        step(kDecayTokenQ8, true);
      } else {
        const uint64_t word = mix(kMarkSeed, cp_[p]);
        if constexpr ((kBasis & kBasisWords) != 0) sink(finish(word));
        advance_token<kBasis>(word, sink);
        const uint16_t md = detail::mark_decay_q8(cp_[p]);
        if (md != kDecayNoneQ8) {
          prev_latin_ = 0;
          step(md, false);
        }
      }
      p = q;
    }
  }

  uint32_t cp_[kWindow + 1];
  uint64_t prev_ = 0, prev2_ = 0, prev_latin_ = 0;
  bool first_ = true;
};

}  // namespace spinarc
