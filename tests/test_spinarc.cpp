// Self-test of the Spinarc v1.0 reference headers. No framework, no input files, deterministic.
//   g++ -std=c++17 -O2 -march=native -Wall -Wextra -Werror -Iinclude tests/test_spinarc.cpp -o t -pthread && ./t
// Build it again with -fsanitize=address,undefined, with -fsanitize=thread, with -DSPN_FORCE_SCALAR and with -DSPN_NO_MMAP.
#include "spinarc/c_api.hpp"
#include "unicode_cases.inc"

#include <array>
#include <cstdarg>
#include <map>
#include <set>

// ---- harness -------------------------------------------------------------------------------------------------------

static int g_checks = 0, g_failed = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_failed; if (g_failed < 40) std::printf("  FAILED %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
#define NEAR(a, b, tol) CHECK(std::fabs(double(a) - double(b)) <= double(tol))

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))  // GCC warns about free() in delete once it has inlined only one of the pair
#else
#define NOINLINE
#endif
static thread_local size_t t_allocations = 0;
static void* counted(size_t n) {
  ++t_allocations;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
NOINLINE void* operator new(size_t n) { return counted(n); }
NOINLINE void* operator new[](size_t n) { return counted(n); }
NOINLINE void operator delete(void* p) noexcept { std::free(p); }
NOINLINE void operator delete[](void* p) noexcept { std::free(p); }
NOINLINE void operator delete(void* p, size_t) noexcept { std::free(p); }
NOINLINE void operator delete[](void* p, size_t) noexcept { std::free(p); }

using namespace spinarc;
static std::mt19937_64 g_rng(7);
static bool g_default_seed = true;
static uint32_t rnd(uint32_t n) { return uint32_t(g_rng() % n); }
// Not std::normal_distribution or std::shuffle: their output differs between standard libraries, and with it the test data.
static float gauss() {
  const double u = (double(g_rng() >> 11) + 1.) * 0x1p-53, v = double(g_rng() >> 11) * 0x1p-53;
  return float(std::sqrt(-2. * std::log(u)) * std::cos(6.283185307179586 * v));
}

// ---- scanner -------------------------------------------------------------------------------------------------------

/// Straightforward re-implementation without windows: the streaming scanner must emit exactly these keys.
static std::vector<uint64_t> reference_scan(const std::string& s) {
  using namespace spinarc::detail;
  std::vector<uint32_t> cp;
  size_t i = 0;
  while (i < s.size()) {
    uint32_t c = decode_utf8(reinterpret_cast<const uint8_t*>(s.data()), s.size(), i);
    if (c == '\n' || c == '\r') { if (!cp.empty() && cp.back() != '\n') cp.push_back('\n'); continue; }
    if (ignorable(c)) continue;
    if (c >= 0xFF61 && c <= 0xFF9F) c = kHalfKana[c - 0xFF61];
    const uint32_t j = cp.empty() ? 0 : compose(cp.back(), c);
    if (j) cp.back() = fold(j); else cp.push_back(fold(c));
  }
  std::vector<uint64_t> k;
  std::vector<uint64_t> words;
  for (size_t p = 0; p < cp.size();) {
    if (cp[p] == '\n') { ++p; continue; }
    const Class c = classify(cp[p]);
    size_t q = p + 1;
    uint64_t w = 0;
    if (c == kSpace) { p = q; continue; }
    if (c == kLetter) {
      while (q < cp.size() && cp[q] != '\n' && classify(cp[q]) == kLetter) ++q;
      std::vector<uint32_t> t{2};
      t.insert(t.end(), cp.begin() + long(p), cp.begin() + long(q));
      t.push_back(3);
      for (size_t a = 0; a < t.size(); ++a)
        for (size_t n = 1; n <= 4 && a + n <= t.size(); ++n) {
          if (n == 1 && (a == 0 || a + 1 == t.size())) continue;
          uint64_t h = 0xC4A5;
          for (size_t b = a; b < a + n; ++b) h = mix(h, t[b]);
          k.push_back(finish(h));
        }
      for (size_t a = p; a < q;) {
        const Script sc = script_of(cp[a]);
        size_t b = a + 1;
        while (b < q && script_of(cp[b]) == sc) ++b;
        if (sc == kHan) {
          while (b + 1 < q && script_of(cp[b]) == kHiragana && !ja_case_particle(cp[b]) && script_of(cp[b + 1]) == kHan) {
            b += 2;
            while (b < q && script_of(cp[b]) == kHan) ++b;
          }
        }
        if (!(a == p && b == q) && (b - a) >= 2) {
          k.push_back(finish(mix(mix(0xC4A5, 2), cp[a])));
          k.push_back(finish(mix(mix(0xC4A5, cp[b - 1]), 3)));
        }
        w = 0x30D5;
        for (size_t x = a; x < b; ++x) w = mix(w, cp[x]);
        k.push_back(finish(w));
        words.push_back(w);
        a = b;
      }
      p = q;
      continue;
    } else if (c == kDigit) {
      while (q < cp.size() && cp[q] != '\n' && (classify(cp[q]) == kDigit || ((cp[q] == '.' || cp[q] == ',') && q + 1 < cp.size() && cp[q + 1] != '\n' && classify(cp[q + 1]) == kDigit))) ++q;
      uint64_t e = 0xD161, n = 0;
      for (size_t b = p; b < q; ++b) {
        if (classify(cp[b]) == kDigit) { ++n; e = mix(e, 0x30 + ((cp[b] >= 0x966 && cp[b] < 0x970 ? cp[b] - 0x966 : cp[b]) & 15)); } else if (cp[b] == '.') e = mix(e, '.');
      }
      k.push_back(finish(e));
      k.push_back(finish(mix(0xD162, n)));
      k.push_back(finish(0xD163));
      w = 0xD163;
    } else {
      w = mix(0x4D4B, cp[p]);
      k.push_back(finish(w));
    }
    words.push_back(w);
    p = q;
  }
  for (size_t a = 0; a < words.size(); ++a) {
    k.push_back(finish(mix(mix(0xB16A, a ? words[a - 1] : 0x5E17), words[a])));
    if (a) k.push_back(finish(mix(mix(0x5B16, a > 1 ? words[a - 2] : 0x5E17), words[a])));
  }
  k.push_back(finish(mix(mix(0xB16A, words.empty() ? 0x5E17 : words.back()), 0xE05)));
  std::sort(k.begin(), k.end());
  return k;
}
static std::vector<uint64_t> scan(const std::string& s) {
  static Scanner sc;
  std::vector<uint64_t> k;
  sc.run(s.data(), s.size(), [&](uint64_t x) { k.push_back(x); });
  std::sort(k.begin(), k.end());
  return k;
}

static void test_scanner() {
  Scanner sc;
  std::vector<uint32_t> cp(Scanner::kWindow + 1);
  for (const UnicodeCase& c : kUnicodeCases) {
    const size_t n = sc.normalize(c.text, std::strlen(c.text), cp.data());
    CHECK(std::vector<uint32_t>(cp.begin(), cp.begin() + long(n)) == c.want);
  }
  uint64_t h = 0;
  for (uint32_t c = 0x80; c < 0x1FFFF; ++c)
    if (c < 0xD800 || c >= 0xE000) h = h * 1000003 + detail::fold(c);
  CHECK(h == kFoldDigest);
  // The same word in any spelling gives the same features.
  CHECK(scan("cafe\xCC\x81") == scan("CAF\xC3\x89"));
  CHECK(scan("ｶﾞｽ料金") == scan("ガス料金"));
  CHECK(scan("ＡＢＣ　１２３") == scan("abc 123"));
  CHECK(scan("zero\xE2\x80\x8Bwidth") == scan("zerowidth"));
  CHECK(scan("I\xCC\x87stanbul") == scan("\xC4\xB0stanbul") && scan("istanbul") == scan("\xC4\xB0stanbul"));
  CHECK(scan("abc") != scan("abd"));
  for (const char* ten : {"\xE0\xA5\xA7\xE0\xA5\xA6", "\xD9\xA1\xD9\xA0", "\xDB\xB1\xDB\xB0", "１０"}) CHECK(scan(ten) == scan("10"));  // Devanagari, two Arabic blocks, full width
  // Windows: long texts, tokens across window borders.
  const char* bits[] = {"hello", " ", "3,141.59", "漢字かな", ".", ",", "e\xCC\x81", " ", "한국어", "x", "42", "!?", "ﾊﾟ", "　"};
  for (int t = 0; t < 60; ++t) {
    std::string s;
    const uint32_t n = 1 + rnd(1500);
    for (uint32_t i = 0; i < n; ++i) s += bits[rnd(uint32_t(sizeof bits / sizeof *bits))];
    CHECK(scan(s) == reference_scan(s));
  }
  // A mark that lies beyond the end of the window still belongs to the last letter in it: NFC and NFD agree at every length.
  for (size_t n = Scanner::kWindow - 3; n <= Scanner::kWindow + 2; ++n)
    for (const auto& [lead, nfc, nfd] : std::vector<std::array<std::string, 3>>{{"a", "\xC3\xA9", "e\xCC\x81"}, {"あ", "が", "か\xE3\x82\x99"}, {"7 ", "\xE1\xBB\x87", "e\xCC\xA3\xCC\x82"}, {"한", "각", "\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"}}) {
      std::string t;
      for (size_t i = 0; i < n; ++i) t += lead;
      CHECK(scan(t + nfc) == scan(t + nfd) && scan(t + nfc + " " + t) == scan(t + nfd + " " + t));
    }
  // Runs longer than a window are split, but every character is still seen.
  for (char c : {'a', '7', ' ', '!'}) CHECK(scan(std::string(10000, c)).size() >= (c == ' ' ? 1u : c == '7' ? 20u : 10000u));
  CHECK(scan("").size() == 1);
  // Arbitrary bytes terminate and agree with the reference.
  for (int t = 0; t < 400; ++t) {
    std::string s(rnd(300), '\0');
    for (char& c : s) c = char(rnd(3) ? 0x80 + rnd(128) : rnd(256));
    CHECK(scan(s) == reference_scan(s));
  }
}

// ---- kernels -------------------------------------------------------------------------------------------------------

static void test_kernels() {
  // Explicit per-coordinate unit-basis identity check across all 256 dimensions (catches 128-bit lane permutations).
  for (uint32_t dim : {64u, 128u, 256u}) {
    for (uint32_t e = 0; e < dim; ++e) {
      std::vector<int8_t> q(dim, 0);
      q[e] = 1;
      std::vector<uint8_t> packed(dim / 2);
      pack_row(q.data(), dim, packed.data());
      Hit h{packed.data(), 1u};
      std::vector<int32_t> acc(dim, 0);
      CHECK(accumulate(&h, 1, dim / 2, acc.data()) == 1);
      for (uint32_t j = 0; j < dim; ++j) CHECK(acc[j] - 8 == int32_t(q[j]));
    }
  }
  for (uint32_t dim : {64u, 128u, 256u})
    for (size_t n : {0u, 1u, 2u, 15u, 16u, 17u, 33u, 200u})
      for (int extreme = 0; extreme < 2; ++extreme) {
        std::vector<int8_t> q(n * dim);
        std::vector<uint8_t> packed(n * dim / 2 + 1);
        std::vector<Hit> hits(n);
        std::vector<int32_t> want(dim, 0), acc(dim, 0);
        int64_t total = 0;
        for (size_t i = 0; i < n; ++i) {
          for (uint32_t j = 0; j < dim; ++j) q[i * dim + j] = int8_t(extreme ? 7 : int(rnd(16)) - 8);
          pack_row(&q[i * dim], dim, &packed[i * dim / 2]);
          hits[i] = {&packed[i * dim / 2], extreme ? 127u : 1 + rnd(127)};
          total += hits[i].weight;
          for (uint32_t j = 0; j < dim; ++j) want[j] += int32_t(hits[i].weight) * (q[i * dim + j] + 8);
        }
        CHECK(accumulate(hits.data(), n, dim / 2, acc.data()) == total);
        CHECK(acc == want);
      }
  std::vector<int8_t> a(256), b(256);
  for (int t = 0; t < 50; ++t) {
    int32_t want = 0;
    for (int j = 0; j < 256; ++j) {
      a[size_t(j)] = int8_t(t == 0 ? 127 : t == 1 ? -127 : int(rnd(255)) - 127);
      b[size_t(j)] = int8_t(t < 2 ? 127 : int(rnd(255)) - 127);
      want += a[size_t(j)] * b[size_t(j)];
    }
    CHECK(dot_i8(a.data(), b.data(), 256) == want);
  }
  for (size_t n : {0u, 1u, 3u, 4u, 9u}) {
    std::vector<int8_t> rows(n * 64 + 1);
    for (int8_t& v : rows) v = int8_t(int(rnd(255)) - 127);
    std::vector<int32_t> out(n + 1, 77);
    dot_i8_rows(a.data(), rows.data(), n, 64, out.data());
    for (size_t r = 0; r < n; ++r) CHECK(out[r] == dot_i8(a.data(), &rows[r * 64], 64));
    CHECK(out[n] == 77);
  }
  {
    std::vector<float> v(96);
    std::vector<int8_t> q(96);
    for (float& x : v) x = gauss();
    const float step = quantize_i8(v.data(), 96, q.data());
    for (size_t j = 0; j < 96; ++j) CHECK(q[j] >= -127 && std::fabs(float(q[j]) * step - v[j]) <= 0.501f * step);
  }
  std::vector<float> x(300), y(300);
  for (size_t n : {0u, 1u, 7u, 8u, 9u, 257u, 300u}) {
    double want = 0;
    for (size_t j = 0; j < 300; ++j) { x[j] = gauss(); y[j] = gauss(); }
    for (size_t j = 0; j < n; ++j) want += double(x[j]) * y[j];
    NEAR(dot_f32(x.data(), y.data(), n), want, 1e-4);
    std::vector<float> z = y;  // exact size: an 8-wide store past n would be caught here and by the sanitizer
    z.resize(n);
    z.shrink_to_fit();
    axpy_f32(2.f, x.data(), z.data(), n);
    for (size_t j = 0; j < n; ++j) NEAR(z[j], y[j] + 2.f * x[j], 1e-5);
    std::vector<int8_t> q(n);
    for (size_t j = 0; j < n; ++j) { q[j] = int8_t(int(j * 37 % 255) - 127); z[j] = y[j]; }
    q.shrink_to_fit();
    axpy_i8(0.01f, q.data(), z.data(), n);
    for (size_t j = 0; j < n; ++j) NEAR(z[j], y[j] + 0.01f * float(q[j]), 1e-5);
  }
  for (size_t n : {0u, 1u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 257u}) {
    std::vector<float> xa(n), xb(n), xz(n);
    double wa = 0, wb = 0, wd = 0;
    for (size_t j = 0; j < n; ++j) {
      xa[j] = gauss(); xb[j] = gauss(); xz[j] = gauss();
      wa += double(xa[j]) * xz[j]; wb += double(xb[j]) * xz[j];
      wd += double(xa[j] - xb[j]) * double(xa[j] - xb[j]);
    }
    xa.shrink_to_fit(); xb.shrink_to_fit(); xz.shrink_to_fit();
    float oa = -1.f, ob = -1.f;
    dot2_f32(xa.data(), xb.data(), xz.data(), n, &oa, &ob);
    NEAR(oa, wa, 1e-4);
    NEAR(ob, wb, 1e-4);
    NEAR(diff_norm2_f32(xa.data(), xb.data(), n), wd, 1e-4);
  }
  for (float v = -90.f; v <= 82.f; v += 0.0137f) NEAR(detail::exp_fast(v) / std::exp(std::min(std::max(v, -87.f), 80.f)), 1.0, 2e-6);
  CHECK(detail::exp_fast(0.f) == 1.f);
}

// ---- tables --------------------------------------------------------------------------------------------------------

struct Image {  // aligned copy at an unrelated address
  Blob blob;
  explicit Image(const std::vector<uint8_t>& v) : blob(Blob::copy_of(v.data(), v.size())) {}
};
static std::vector<uint64_t> random_keys(size_t n) {
  std::set<uint64_t> s;
  while (s.size() < n) s.insert(finish(g_rng()));
  std::vector<uint64_t> k(s.begin(), s.end());
  detail::shuffle(k, g_rng);
  return k;
}
static std::vector<float> random_rows(size_t n, uint32_t dim) {
  std::vector<float> r(n * dim);
  for (size_t i = 0; i < n; ++i) {
    const float s = 0.2f + float(rnd(100)) / 50.f;
    for (uint32_t j = 0; j < dim; ++j) r[i * dim + j] = s * gauss();
  }
  return r;
}
static bool find_one(const TableView& v, uint64_t key, const uint8_t** row, uint32_t* w) {
  Hit h;
  if (lookup(v, &key, 1, &h) == 0) return false;
  *row = h.row;
  *w = h.weight;
  return true;
}

static void test_tables() {
  const uint32_t dim = 64;
  const size_t n = 5800;  // 1,024 buckets at 57% load
  const auto keys = random_keys(n + 60000);
  const std::vector<uint64_t> base_keys(keys.begin(), keys.begin() + long(n));
  const auto rows = random_rows(n, dim);
  std::vector<uint8_t> img;
  BaseSpec spec;
  spec.dim = dim;
  CHECK(build_base(spec, base_keys, rows, std::vector<float>(dim, 0.01f), &img) == Status::kOk);
  const Image base_mem(img);
  BaseTable base;
  CHECK(parse_base(base_mem.blob.data(), base_mem.blob.size(), &base) == Status::kOk);
  CHECK(verify_digest(base.header));
  const TableView bv = make_view(base);
  const uint8_t* row;
  uint32_t w;
  for (size_t i = 0; i < n; ++i) CHECK(find_one(bv, base_keys[i], &row, &w) && row == base.rows + i * dim / 2 && w > 0);
  size_t false_hits = 0;
  for (size_t i = n; i < keys.size(); ++i) false_hits += find_one(bv, keys[i], &row, &w);
  CHECK(false_hits <= 4);  // expected about 0.1 in 60,000
  auto dup = base_keys;
  dup[1] = dup[0];
  std::vector<uint8_t> bad;
  CHECK(build_base(spec, dup, rows, std::vector<float>(dim, 0.f), &bad) == Status::kDuplicate && bad.empty());

  // Deltas: replacements, new keys, both, and more than 5,000 keys in total over the two sizes.
  for (const auto& [replace, fresh] : std::vector<std::pair<size_t, size_t>>{{0, 0}, {300, 0}, {0, 300}, {1000, 1500}, {200, 3400}}) {
    std::vector<uint64_t> dk(base_keys.begin(), base_keys.begin() + long(replace));
    dk.insert(dk.end(), keys.begin() + long(n), keys.begin() + long(n + fresh));
    const auto dr = random_rows(dk.size(), dim);
    std::vector<uint8_t> dimg;
    DeltaReport rep;
    CHECK(compile_delta(base, dk, dr, nullptr, &dimg, &rep) == Status::kOk);
    CHECK(rep.replaced == replace && rep.inserted + rep.aliased == fresh && rep.aliased <= 1);
    const Image delta_mem(dimg);  // a separate allocation: nothing may depend on base and delta being adjacent
    DeltaTable delta;
    CHECK(parse_delta(delta_mem.blob.data(), delta_mem.blob.size(), base, &delta) == Status::kOk);
    const TableView tv = make_view(base, delta);
    size_t not_own = 0;  // an aliased key is not stored: it finds nothing or the row of the key it cannot be told apart from
    for (size_t i = 0; i < dk.size(); ++i) not_own += !find_one(tv, dk[i], &row, &w) || row != delta.rows + i * dim / 2;
    CHECK(not_own == rep.aliased);
    for (size_t i = replace; i < n; ++i) CHECK(find_one(tv, base_keys[i], &row, &w) && row == base.rows + i * dim / 2);

    // Encoding through the remap equals a brute-force sum over the merged table.
    for (int t = 0; t < 20; ++t) {
      std::vector<uint64_t> q;
      for (int i = 0; i < 70; ++i) q.push_back(keys[rnd(uint32_t(n + fresh + 500))]);
      std::vector<Hit> hits(q.size());
      const size_t k = lookup(tv, q.data(), q.size(), hits.data());
      std::vector<int32_t> acc(dim, 0), want(dim, 0);
      accumulate(hits.data(), k, dim / 2, acc.data());
      for (uint64_t key : q) {
        if (!find_one(tv, key, &row, &w)) continue;
        for (uint32_t j = 0; j < dim; ++j) want[j] += int32_t(w) * ((row[j / 64 * 32 + j % 32] >> (j % 64 < 32 ? 0 : 4)) & 15);
      }
      CHECK(acc == want);
    }
  }
  // Too many keys: an error, no output, and the base still answers for every key.
  {
    std::vector<uint64_t> dk(keys.begin() + long(n), keys.begin() + long(n + 5000));
    std::vector<uint8_t> dimg;
    CHECK(compile_delta(base, dk, random_rows(dk.size(), dim), nullptr, &dimg) == Status::kIndexFull && dimg.empty());
    for (size_t i = 0; i < n; ++i) CHECK(find_one(bv, base_keys[i], &row, &w));
  }
  // A failed insertion leaves the builder exactly as it was, at any load.
  {
    detail::IndexBuilder ix(64, 64);
    std::map<uint64_t, uint32_t> in;
    uint32_t fails = 0;
    for (uint32_t i = 0; fails < 50 && i < 5000; ++i) {
      const std::vector<Bucket10> before = ix.buckets();
      const uint64_t h = keys[i];
      if (ix.insert(h, i, 1) == Status::kOk) in[h] = i;
      else { ++fails; CHECK(std::memcmp(before.data(), ix.buckets().data(), before.size() * sizeof(Bucket10)) == 0); }
      ix.commit();
    }
    CHECK(in.size() > 600 && fails == 50 && ix.verify());  // more than 94% of 640 slots
  }
  // Wrong base, wrong kind, misaligned, truncated.
  std::vector<uint8_t> dimg, other;
  CHECK(compile_delta(base, {keys[n]}, random_rows(1, dim), nullptr, &dimg) == Status::kOk);
  CHECK(build_base(spec, base_keys, random_rows(n, dim), std::vector<float>(dim, 0.f), &other) == Status::kOk);
  const Image om(other), dm(dimg);
  BaseTable ob;
  DeltaTable d;
  CHECK(parse_base(om.blob.data(), om.blob.size(), &ob) == Status::kOk);
  CHECK(parse_delta(dm.blob.data(), dm.blob.size(), ob, &d) == Status::kDigestMismatch);
  CHECK(parse_base(dm.blob.data(), dm.blob.size(), &ob) == Status::kUnsupported);
  CHECK(parse_base(base_mem.blob.data() + 4, base_mem.blob.size() - 4, &ob) == Status::kMisaligned);
  CHECK(parse_base(base_mem.blob.data(), base_mem.blob.size() - 1, &ob) == Status::kTruncated);
  CHECK(parse_base(nullptr, 0, &ob) == Status::kTruncated);
}

/// Changes a finished file and gives it a valid digest again: what somebody could do who wants to be believed.
struct Forged {
  std::vector<uint8_t> v;
  explicit Forged(std::vector<uint8_t> image) : v(std::move(image)) {}
  FileHeader header() const { FileHeader h; std::memcpy(&h, v.data(), sizeof h); return h; }
  uint32_t entry(uint32_t tag) const {
    for (uint32_t i = 0; i < header().n_sections; ++i) { SectionEntry e; std::memcpy(&e, &v[sizeof(FileHeader) + i * sizeof e], sizeof e); if (e.tag == tag) return i; }
    std::abort();
  }
  /// Overwrites element `at` of a section with x.
  template <class T>
  Forged& put(uint32_t tag, size_t at, T x) {
    SectionEntry e;
    std::memcpy(&e, &v[sizeof(FileHeader) + entry(tag) * sizeof e], sizeof e);
    std::memcpy(&v[size_t(e.offset) + at * sizeof(T)], &x, sizeof x);
    return seal();
  }
  /// Changes the tag in the section table.
  Forged& rename(uint32_t tag, uint32_t to) { std::memcpy(&v[sizeof(FileHeader) + entry(tag) * sizeof(SectionEntry)], &to, 4); return seal(); }
  Forged& seal() {
    const uint64_t d = digest64(v.data() + sizeof(FileHeader), v.size() - sizeof(FileHeader));
    std::memcpy(&v[offsetof(FileHeader, content_digest)], &d, 8);
    return *this;
  }
  Blob blob() const { return Blob::copy_of(v.data(), v.size()); }
};

static void test_blobs_and_headers() {
  // A blob is false exactly if it holds no bytes, and a size close to the address space is refused, not wrapped around.
  const uint8_t byte = 7;
  for (size_t n : {SIZE_MAX, SIZE_MAX - 16, SIZE_MAX - 71, SIZE_MAX - 72, size_t(PTRDIFF_MAX) + 1, size_t(PTRDIFF_MAX) - 71}) CHECK(!Blob::copy_of(&byte, n));
  CHECK(!Blob::copy_of(nullptr, 0) && !Blob::copy_of(&byte, 0) && !Blob::copy_of(nullptr, 5) && !Blob() && !Blob::open(nullptr) && !Blob::open("/nonexistent/x"));
  CHECK(Blob::copy_of(&byte, 1) && Blob::copy_of(&byte, 1).size() == 1);
  const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".") + "/spn_empty_" + std::to_string(unsigned(reinterpret_cast<uintptr_t>(&byte) ^ clock())) + ".bin";
  std::FILE* f = std::fopen(path.c_str(), "wb");
  CHECK(f != nullptr);
  if (f) std::fclose(f);
  CHECK(!Blob::open(path.c_str()));
  std::remove(path.c_str());

  const uint32_t dim = 64;
  std::vector<uint8_t> img;
  BaseSpec spec;
  spec.dim = dim;
  CHECK(build_base(spec, random_keys(50), random_rows(50, dim), std::vector<float>(dim, 0.f), &img) == Status::kOk);
  const auto parse = [](const Forged& g) { const Blob b = g.blob(); BaseTable t; return parse_base(b.data(), b.size(), &t); };
  CHECK(parse(Forged(img)) == Status::kOk);
  Forged g(img);
  FileHeader h = g.header();
  h.base_digest = 1;  // only a delta or a head belongs to another file
  std::memcpy(g.v.data(), &h, sizeof h);
  CHECK(parse(g) == Status::kCorrupt);
  CHECK(parse(Forged(img).rename(kSecKeys, kSecMean)) == Status::kCorrupt);  // two sections of one name
  CHECK(parse(Forged(img).rename(kSecKeys, 0x12345678)) == Status::kOk);     // an unknown section is ignored
  CHECK(parse(Forged(img).rename(kSecRows, 0x12345678)) == Status::kCorrupt);  // a missing one is not "no such file"
  for (float x : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1e30f}) CHECK(parse(Forged(img).put(kSecMean, 3, x)) == Status::kCorrupt);
}

/// Damaged files are either rejected or harmless: whatever parse accepts must be safe to use (the sanitizer watches).
static void test_damaged_files() {
  const uint32_t dim = 64;
  const auto keys = random_keys(420);
  std::vector<uint8_t> img, dimg;
  BaseSpec spec;
  spec.dim = dim;
  CHECK(build_base(spec, {keys.begin(), keys.begin() + 400}, random_rows(400, dim), std::vector<float>(dim, 0.f), &img) == Status::kOk);
  const Image bm(img);
  BaseTable base;
  CHECK(parse_base(bm.blob.data(), bm.blob.size(), &base) == Status::kOk);
  CHECK(compile_delta(base, {keys.begin() + 380, keys.end()}, random_rows(40, dim), std::vector<float>(dim, 0.1f).data(), &dimg) == Status::kOk);
  std::unique_ptr<Scratch> s(new Scratch);
  Encoding e;
  size_t accepted = 0;
  std::vector<uint64_t> k(keys);
  for (int t = 0; t < 6000; ++t) {
    const bool is_delta = t & 1;
    std::vector<uint8_t> v = is_delta ? dimg : img;
    const uint32_t flips = 1 + rnd(3);
    for (uint32_t f = 0; f < flips; ++f) {
      const uint32_t area = rnd(4) ? 128 + 32 * 6 : uint32_t(v.size());  // mostly the header and the section table
      v[rnd(std::min<uint32_t>(area, uint32_t(v.size())))] = uint8_t(rnd(256));
    }
    if (rnd(8) == 0) v.resize(rnd(uint32_t(v.size())) + 1);
    const Image m(v);
    BaseTable b = base;
    DeltaTable d;
    TableView view;
    if (is_delta) {
      if (parse_delta(m.blob.data(), m.blob.size(), base, &d) != Status::kOk) continue;
      view = make_view(base, d);
    } else {
      if (parse_base(m.blob.data(), m.blob.size(), &b) != Status::kOk) continue;
      view = make_view(b);
    }
    ++accepted;
    std::vector<Hit> hits(k.size());
    const size_t n = lookup(view, k.data(), k.size(), hits.data());
    std::vector<int32_t> acc(view.dim, 0);
    accumulate(hits.data(), n, view.row_bytes, acc.data());
    encode(view, "book a table for 4", 18, *s, &e);
  }
  CHECK(accepted > 100 && accepted < 6000);
}

// ---- live head -----------------------------------------------------------------------------------------------------

struct Points {
  uint32_t dim;
  std::vector<float> centre;
  Points(uint32_t k, uint32_t d) : dim(d), centre(size_t(k) * d) {
    for (float& v : centre) v = gauss();
    for (uint32_t c = 0; c < k; ++c) centre[size_t(c) * d] += 3.f;  // a direction all vectors share, as in real text
  }
  std::vector<float> draw(uint32_t c, float noise = 1.f) const {
    std::vector<float> z(dim);
    float n = 0;
    for (uint32_t j = 0; j < dim; ++j) { z[j] = centre[size_t(c) * dim + j] + noise * gauss(); n += z[j] * z[j]; }
    for (float& v : z) v /= std::sqrt(n);
    return z;
  }
};
/// |grad J| / lambda and |W| from first principles in double precision, reconstructing prototype priors directly from
/// surviving examples (never reading h.prior_weights()).
static std::pair<double, double> true_certificate(const LiveHead& h, double lambda = -1.0) {
  if (lambda < 0.0) lambda = double(h.config().lambda);
  const uint32_t dim = h.dim(), d = dim + 1;
  std::vector<std::vector<float>> w(h.classes(), std::vector<float>(d));
  std::vector<uint32_t> act;
  for (uint32_t c = 0; c < h.classes(); ++c) {
    h.weights(c, w[c].data());
    if (h.active(c)) act.push_back(c);
  }
  struct Surv { uint64_t id; uint32_t y; std::vector<float> z; };
  std::vector<Surv> surv;
  h.for_each_example([&](uint64_t id, uint32_t y, const float* z, float) {
    surv.push_back({id, y, std::vector<float>(z, z + dim)});
  });
  std::sort(surv.begin(), surv.end(), [](const Surv& a, const Surv& b) { return a.id < b.id; });
  std::vector<std::vector<double>> w0(h.classes(), std::vector<double>(d, 0.0));
  if (h.config().proto_weight > 0.f && !act.empty()) {
    std::vector<std::vector<double>> psum(h.classes(), std::vector<double>(dim, 0.0));
    std::vector<uint32_t> cnt(h.classes(), 0);
    for (const auto& e : surv) {
      ++cnt[e.y];
      for (uint32_t j = 0; j < dim; ++j) psum[e.y][j] += double(e.z[j]);
    }
    std::vector<double> u0(d, 0.0);
    for (uint32_t c : act) {
      if (cnt[c] == 0) continue;
      double n2 = 0.0;
      for (uint32_t j = 0; j < dim; ++j) n2 += psum[c][j] * psum[c][j];
      const double sc = n2 > 1e-12 ? double(h.config().proto_weight) / std::sqrt(n2) : 0.0;
      for (uint32_t j = 0; j < dim; ++j) {
        w0[c][j] = sc * psum[c][j];
        u0[j] += w0[c][j] / double(act.size());
      }
    }
    for (uint32_t c : act)
      for (uint32_t j = 0; j < dim; ++j) w0[c][j] -= u0[j];
  }
  std::vector<double> g(size_t(h.classes()) * d, 0.0);
  double w2 = 0, g2 = 0;
  for (uint32_t c : act)
    for (uint32_t j = 0; j < d; ++j) {
      g[size_t(c) * d + j] = lambda * (double(w[c][j]) - w0[c][j]);
      w2 += double(w[c][j]) * w[c][j];
    }
  for (const auto& e : surv) {
    std::vector<double> l(h.classes(), -1e300);
    double mx = -1e300, s = 0;
    for (uint32_t c : act) {
      double v = double(w[c][d - 1]);
      for (uint32_t j = 0; j < dim; ++j) v += double(w[c][j]) * double(e.z[j]);
      l[c] = v;
      mx = std::max(mx, v);
    }
    for (uint32_t c : act) s += std::exp(l[c] - mx);
    for (uint32_t c : act) {
      const double r = std::exp(l[c] - mx) / s - (c == e.y);
      for (uint32_t j = 0; j < d; ++j) g[size_t(c) * d + j] += r * (j < dim ? double(e.z[j]) : 1.0);
    }
  }
  for (double v : g) g2 += v * v;
  return {std::sqrt(g2) / lambda, std::sqrt(w2)};
}
static double distance(const LiveHead& a, const LiveHead& b) {
  const uint32_t d = a.dim() + 1;
  std::vector<float> x(d), y(d);
  double num = 0, den = 0;
  for (uint32_t c = 0; c < a.classes(); ++c) {
    a.weights(c, x.data());
    b.weights(c, y.data());
    for (uint32_t j = 0; j < d; ++j) { num += double(x[j] - y[j]) * double(x[j] - y[j]); den += double(y[j]) * y[j]; }
  }
  return std::sqrt(num / std::max(den, 1e-30));
}
static LiveHead solved(LiveHead h) {
  CHECK(h.compact(1e-4f, 200).certificate <= 1e-3 * h.compact(1e-4f, 200).norm + 1e-6);
  return h;
}

static void test_live_head() {
  const uint32_t dim = 64, k = 30;
  const Points pts(k + 2, dim);
  LiveHead h(dim);
  uint32_t c;
  for (uint32_t i = 0; i < k; ++i) CHECK(h.add_class(&c) == Status::kOk && c == i);
  struct Ex { uint64_t id; uint32_t c; std::vector<float> z; };
  std::vector<Ex> live;
  for (uint32_t i = 0; i < k * 8; ++i) {
    Ex e{0, i % k, pts.draw(i % k)};
    CHECK(h.append(e.z.data(), 1.f, e.c, &e.id) == Status::kOk);
    live.push_back(e);
  }
  const auto rep = h.compact();
  CHECK(rep.converged && h.compact().iterations == 0);
  const auto cert = true_certificate(h);
  NEAR(rep.certificate, cert.first, 2e-3 * cert.second);  // the reported certificate is the real one
  NEAR(rep.norm, cert.second, 1e-3 * cert.second);
  CHECK(cert.first <= 3e-3 * cert.second);

  // Learn, then unlearn the same example: back to the start.
  {
    LiveHead t = h;
    const auto z = pts.draw(3);
    uint64_t id;
    CHECK(t.learn(z.data(), 1.f, 3, &id) == Status::kOk && t.shots(3) == 9);
    CHECK(distance(t, solved(t)) < 0.02);
    CHECK(t.unlearn(id) == Status::kOk && t.shots(3) == 8 && t.unlearn(id) == Status::kNotFound);
    CHECK(distance(t, h) < 0.02);
  }
  // A long mixed stream must not drift away or blow up (the failure of the Round-3 solver).
  {
    LiveHead t = h;
    auto now = live;
    for (int op = 0; op < 1500; ++op) {
      if (op % 2 == 0) {
        Ex e{0, rnd(k), {}};
        e.z = pts.draw(e.c);
        CHECK(t.learn(e.z.data(), 1.f, e.c, &e.id) == Status::kOk);
        now.push_back(e);
      } else {
        const size_t i = rnd(uint32_t(now.size()));
        CHECK(t.unlearn(now[i].id) == Status::kOk);
        now[i] = now.back();
        now.pop_back();
      }
    }
    CHECK(t.examples() == now.size());
    const LiveHead s = solved(t);
    CHECK(distance(t, s) < 0.015);
    CHECK(distance(t, s) < 0.5 * distance(h, s));
  }
  // One class grows far beyond the others.
  {
    LiveHead t = h;
    for (int i = 0; i < 400; ++i) { const auto z = pts.draw(5, 1.5f); CHECK(t.learn(z.data(), 1.f, 5, nullptr) == Status::kOk); }
    CHECK(distance(t, solved(t)) < 0.01);
  }
  // Copies of one text, first with one label, then contradicting it.
  {
    LiveHead t = h;
    const auto z = pts.draw(1);
    std::vector<uint64_t> ids;
    for (int i = 0; i < 60; ++i) { ids.push_back(0); CHECK(t.learn(z.data(), 1.f, i < 30 ? 1 : 2 + i % 2, &ids.back()) == Status::kOk); }
    CHECK(distance(t, solved(t)) < 0.05);
    for (uint64_t id : ids) CHECK(t.unlearn(id) == Status::kOk);
    CHECK(distance(t, h) < 0.04);
  }
  // Full solves that used to stall: every tool claims the same text; two tools have hundreds of examples that overlap.
  {
    LiveHead t = h;
    const auto z = pts.draw(1);
    for (uint32_t i = 0; i < k; ++i) CHECK(t.learn(z.data(), 1.f, i, nullptr) == Status::kOk);
    CHECK(t.compact(1e-3f, 60).converged);
    for (int i = 0; i < 900; ++i) CHECK(t.append(pts.draw(5 + i % 2, 2.f).data(), 1.f, 5 + (i % 7 ? i % 2 : 1 - i % 2), nullptr) == Status::kOk);
    CHECK(t.compact(1e-3f, 60).converged);
  }
  // Forget a whole tool, one example at a time, down to nothing; also with two and three tools.
  for (uint32_t classes : {2u, 3u, k}) {
    LiveHead t(dim);
    std::vector<uint64_t> mine;
    for (uint32_t i = 0; i < classes; ++i) t.add_class(&c);
    for (const Ex& e : live)
      if (e.c < classes) { uint64_t id; t.append(e.z.data(), 1.f, e.c, &id); if (e.c == 0) mine.push_back(id); }
    t.compact();
    for (uint64_t id : mine) CHECK(t.unlearn(id) == Status::kOk);
    CHECK(t.shots(0) == 0 && distance(t, solved(t)) < 0.06);
    HeadSnapshot s;
    t.snapshot(s);
    CHECK(std::find(s.routable.begin(), s.routable.end(), 0u) == s.routable.end() && s.routable.size() == classes - 1);
  }
  // New and removed classes.
  {
    LiveHead t = h;
    CHECK(t.add_class(&c) == Status::kOk && c == k && t.shots(c) == 0);
    for (int i = 0; i < 5; ++i) { const auto z = pts.draw(k); CHECK(t.learn(z.data(), 1.f, c, nullptr) == Status::kOk); }
    CHECK(distance(t, solved(t)) < 0.03);
    HeadSnapshot s;
    t.snapshot(s);
    std::vector<float> l(s.routable.size());
    int right = 0;
    for (int i = 0; i < 50; ++i) {
      const auto z = pts.draw(k, 0.5f);
      s.logits(z.data(), l.data());
      right += s.routable[size_t(std::max_element(l.begin(), l.end()) - l.begin())] == k;
    }
    CHECK(right >= 48);
    CHECK(t.remove_class(4) == Status::kOk && !t.active(4) && t.remove_class(4) == Status::kNotFound);
    CHECK(t.learn(pts.draw(4).data(), 1.f, 4, nullptr) == Status::kNotFound);
    CHECK(t.compact(1e-3f).converged && true_certificate(t).first < 3e-3 * true_certificate(t).second);
  }
  // Background compaction: the copy catches up with everything that happened meanwhile.
  {
    LiveHead now = h, copy = h;
    copy.compact(1e-4f, 200);
    std::vector<uint64_t> ids;
    CHECK(now.add_class(&c) == Status::kOk);
    for (int i = 0; i < 40; ++i) { ids.push_back(0); const uint32_t y = rnd(k + 1); now.learn(pts.draw(y).data(), 1.f, y, &ids.back()); }
    for (int i = 0; i < 10; ++i) now.unlearn(ids[size_t(i)]);
    now.unlearn(live[0].id);
    now.remove_class(7);
    copy.catch_up(now);
    std::set<uint64_t> a, b;
    now.for_each_example([&](uint64_t id, uint32_t, const float*, float) { a.insert(id); });
    copy.for_each_example([&](uint64_t id, uint32_t, const float*, float) { b.insert(id); });
    CHECK(a == b && !copy.active(7) && copy.shots(k) == now.shots(k));
    CHECK(distance(copy, solved(now)) < 0.03);
    uint64_t next;
    copy.learn(pts.draw(1).data(), 1.f, 1, &next);
    CHECK(!a.count(next) && next > *a.rbegin());
  }
  // Tools that arrive one after the other, each with its examples, and never a compaction: the normalisers of the first
  // examples were measured with two tools and must not be used for sixty.
  {
    const uint32_t many = 60;
    const Points q(many, dim);
    LiveHead t(dim);
    for (uint32_t i = 0; i < many; ++i) {
      CHECK(t.add_class(&c) == Status::kOk);
      for (int j = 0; j < 8; ++j) CHECK(t.learn(q.draw(i, 1.5f).data(), 1.f, i, nullptr) == Status::kOk);
      if (i == 9 || i == 29 || i == many - 1) CHECK(distance(t, solved(t)) < 0.014);
    }
  }
  // The number of tools goes up and down again: 12, 1, 20, 0, 15. Then tools lose all examples and get new ones.
  {
    LiveHead t(dim);
    std::vector<uint32_t> here;
    for (size_t want : {12u, 1u, 20u, 0u, 15u}) {
      while (here.size() < want) {
        CHECK(t.add_class(&c) == Status::kOk);
        here.push_back(c);
        for (int j = 0; j < 8; ++j) CHECK(t.learn(pts.draw(c % k).data(), 1.f, c, nullptr) == Status::kOk);
      }
      while (here.size() > want) { CHECK(t.remove_class(here.back()) == Status::kOk); here.pop_back(); }
      CHECK(t.examples() == want * 8 && (want == 0 || distance(t, solved(t)) < 0.02));
    }
    for (uint32_t round = 0; round < 30; ++round) {
      const uint32_t y = here[round % 6];
      std::vector<uint64_t> ids;
      t.for_each_example([&](uint64_t id, uint32_t e, const float*, float) { if (e == y) ids.push_back(id); });
      for (uint64_t id : ids) CHECK(t.unlearn(id) == Status::kOk);
      CHECK(t.shots(y) == 0);
      for (int j = 0; j < 8; ++j) CHECK(t.learn(pts.draw(y % k).data(), 1.f, y, nullptr) == Status::kOk);
    }
    CHECK(distance(t, solved(t)) < 0.012);  // 480 updates without a compaction
  }
  // Bad input changes nothing.
  std::vector<float> nan(dim, std::numeric_limits<float>::quiet_NaN()), w0(dim + 1, 0.f), before(dim + 1), after(dim + 1);
  const float inf = std::numeric_limits<float>::infinity();
  h.weights(0, before.data());
  CHECK(h.learn(nan.data(), 1.f, 0, nullptr) == Status::kInvalidArgument && h.learn(live[0].z.data(), 1.f, 999, nullptr) == Status::kNotFound);
  for (float r : {nan[0], inf, -inf, -50.f}) CHECK(h.learn(live[0].z.data(), r, 0, nullptr) == Status::kInvalidArgument && h.append(live[0].z.data(), r, 0, nullptr) == Status::kInvalidArgument);
  CHECK(h.learn(nullptr, 1.f, 0, nullptr) == Status::kInvalidArgument && h.learn(std::vector<float>(dim, 1.f).data(), 1.f, 0, nullptr) == Status::kInvalidArgument);  // not a unit vector
  CHECK(h.restore(live[0].z.data(), 1.f, 0, live[0].id) == Status::kDuplicate && h.restore(live[0].z.data(), 1.f, 0, 0) == Status::kInvalidArgument);
  CHECK(h.set_weights(0, w0.data()) == Status::kInvalidArgument);  // only before the first example
  h.weights(0, after.data());
  CHECK(before == after && h.examples() == live.size());
  // Setting weights: refused for a removed class (also if it was the only one) and for values that are no weights.
  {
    LiveHead t(dim);
    t.add_class(&c);
    CHECK(t.set_weights(0, nullptr) == Status::kInvalidArgument && t.set_weights(1, w0.data()) == Status::kInvalidArgument);
    for (float bad : {nan[0], inf, 1e30f}) { auto v = w0; v[5] = bad; CHECK(t.set_weights(0, v.data()) == Status::kInvalidArgument); }
    t.weights(0, after.data());
    CHECK(after == w0);
    CHECK(t.remove_class(0) == Status::kOk && t.set_weights(0, w0.data()) == Status::kInvalidArgument);
    CHECK(t.add_class(&c) == Status::kOk && c == 1 && t.add_class(&c) == Status::kOk);
    for (int i = 0; i < 6; ++i) CHECK(t.learn(pts.draw(uint32_t(1 + i % 2)).data(), 1.f, uint32_t(1 + i % 2), nullptr) == Status::kOk);
    CHECK(distance(t, solved(t)) < 0.05);
  }
  // Huge but legal weights, as a crafted file could contain them: every number stays finite.
  {
    LiveHead t(dim);
    for (int i = 0; i < 3; ++i) t.add_class(&c);
    for (uint32_t i = 0; i < 3; ++i) { std::vector<float> v(dim + 1, i == 1 ? 0.f : i ? -9e6f : 9e6f); CHECK(t.set_weights(i, v.data()) == Status::kOk); }
    uint64_t ids[9];
    for (int i = 0; i < 9; ++i) CHECK(t.learn(pts.draw(uint32_t(i % 3)).data(), 1.f, uint32_t(i % 3), &ids[i]) == Status::kOk);
    CHECK(t.add_class(&c) == Status::kOk);
    CHECK(t.compact().converged);
    for (uint32_t i = 0; i < 4; ++i) { t.weights(i, after.data()); CHECK(detail::all_within(after.data(), dim + 1, 100.f)); }
    // Without examples the optimum is zero, and rounding residue does not keep compact() from saying so.
    for (uint64_t id : ids) CHECK(t.unlearn(id) == Status::kOk);
    CHECK(t.compact().converged);
    for (uint32_t i = 0; i < 4; ++i) { t.weights(i, after.data()); CHECK(detail::all_within(after.data(), dim + 1, 1e-3f)); }
  }
  // Regression: huge legal weights (+9e6f) on an empty class followed by >4 append()s on another class, then learn() on the
  // huge class (start_at_prior drops its logit by 9e6 while >4 examples still hold anchor = +9e6; sum_ must never hit 0/0 NaN).
  {
    LiveHead t(dim);
    for (int i = 0; i < 3; ++i) t.add_class(&c);
    CHECK(t.set_weights(0, std::vector<float>(dim + 1, 9e6f).data()) == Status::kOk);
    CHECK(t.set_weights(2, std::vector<float>(dim + 1, -9e6f).data()) == Status::kOk);
    for (int i = 0; i < 8; ++i) CHECK(t.append(pts.draw(1).data(), 1.f, 1, nullptr) == Status::kOk);
    CHECK(t.learn(pts.draw(0).data(), 1.f, 0, nullptr) == Status::kOk);
    CHECK(t.add_class(&c) == Status::kOk);
    CHECK(t.learn(pts.draw(2).data(), 1.f, 2, nullptr) == Status::kOk);
    for (uint32_t i = 0; i < 4; ++i) { t.weights(i, after.data()); CHECK(detail::all_within(after.data(), dim + 1, kMaxWeight)); }
    CHECK(t.compact().converged);
    for (uint32_t i = 0; i < 4; ++i) { t.weights(i, after.data()); CHECK(detail::all_within(after.data(), dim + 1, 100.f)); }
  }
  // Anderson Mixer & compact() edge cases: 0 classes, 1 class (0 and 6 examples), huge weights with 0 examples, remove down to 1/0.
  {
    LiveHead e0(dim);
    CHECK(e0.compact().converged && e0.compact().iterations == 0);
    CHECK(e0.add_class(&c) == Status::kOk && e0.compact().converged);
    for (int i = 0; i < 6; ++i) CHECK(e0.learn(pts.draw(0).data(), 1.f, 0, nullptr) == Status::kOk);
    CHECK(e0.compact().converged);
    LiveHead e3(dim);
    for (int i = 0; i < 3; ++i) e3.add_class(&c);
    CHECK(e3.set_weights(0, std::vector<float>(dim + 1, 9e6f).data()) == Status::kOk);
    CHECK(e3.set_weights(2, std::vector<float>(dim + 1, -9e6f).data()) == Status::kOk);
    CHECK(e3.compact().converged);  // compact directly from +-9e6f with 0 examples
    for (int i = 0; i < 12; ++i) CHECK(e3.learn(pts.draw(uint32_t(i % 3)).data(), 1.f, uint32_t(i % 3), nullptr) == Status::kOk);
    CHECK(e3.remove_class(2) == Status::kOk && e3.remove_class(1) == Status::kOk && e3.compact().converged);
    CHECK(e3.remove_class(0) == Status::kOk && e3.compact().converged);
  }
  // Sliced renewal & far_pair torture: 900 examples (4 slices of 256 slots), slots freed & reused behind/at/ahead of renewal_.next,
  // interleaved with young-class link_neighbours, add_class, and remove_class while renewals are mid-flight.
  {
    LiveHead::Config cfg;
    cfg.renew_scan = 64;
    cfg.renew_haste = 1.f;
    cfg.renew_cls_step = 0.05f;
    const uint32_t kc = 20;
    const Points qp(kc + 8, dim);
    LiveHead t(dim, cfg);
    for (uint32_t i = 0; i < kc; ++i) CHECK(t.add_class(&c) == Status::kOk);
    std::vector<uint64_t> slot_ids;
    for (uint32_t i = 0; i < 900; ++i) {
      uint64_t id;
      CHECK(t.append(qp.draw(i % kc).data(), 1.f, i % kc, &id) == Status::kOk);
      slot_ids.push_back(id);
    }
    CHECK(t.compact().converged);
    uint32_t active_hi = kc;
    std::vector<bool> alive_cls(kc + 8, false);
    for (uint32_t i = 0; i < kc; ++i) alive_cls[i] = true;
    for (int op = 0; op < 450; ++op) {
      // Target early slots (<256, behind cursor), mid slots (256..512, at cursor), and late slots (>512, ahead of cursor).
      const size_t band = op % 3 == 0 ? rnd(220) : op % 3 == 1 ? 220 + rnd(260) : 480 + rnd(uint32_t(slot_ids.size() - 480));
      const size_t pick = std::min(band, slot_ids.size() - 1);
      CHECK(t.unlearn(slot_ids[pick]) == Status::kOk);
      uint32_t yc = rnd(active_hi);
      while (!alive_cls[yc]) yc = (yc + 1) % active_hi;
      uint64_t nid = 0;
      CHECK(t.learn(qp.draw(yc, 1.2f).data(), 1.f, yc, &nid) == Status::kOk);
      slot_ids[pick] = nid;  // reuses the just-freed slot index!
      if (op == 90 || op == 210 || op == 330) {
        CHECK(t.add_class(&c) == Status::kOk);
        alive_cls[c] = true;
        active_hi = c + 1;
        for (int j = 0; j < 4; ++j) {  // young class triggers link_neighbours across renewed & unrenewed slots
          uint64_t yid = 0;
          CHECK(t.learn(qp.draw(c).data(), 1.f, c, &yid) == Status::kOk);
          slot_ids.push_back(yid);
        }
      }
      if (op == 160 || op == 290) {
        const uint32_t kill = op == 160 ? 3u : 11u;
        alive_cls[kill] = false;
        CHECK(t.remove_class(kill) == Status::kOk);
        std::vector<uint64_t> kept;
        t.for_each_example([&](uint64_t eid, uint32_t, const float*, float) { kept.push_back(eid); });
        slot_ids = std::move(kept);
      }
    }
    CHECK(distance(t, solved(t)) < 0.025);
  }
  // The int8 snapshot ranks like the float head.
  HeadSnapshot s;
  h.snapshot(s);
  std::vector<float> l(k), w(dim + 1);
  for (int t = 0; t < 100; ++t) {
    const auto z = pts.draw(rnd(k));
    s.logits(z.data(), l.data());
    double off = 0;
    std::vector<double> diff;
    for (uint32_t i = 0; i < k; ++i) {
      h.weights(i, w.data());
      diff.push_back(double(l[i]) - double(dot_f32(w.data(), z.data(), dim)) - double(w[dim]));
      off += diff.back() / k;
    }
    for (double v : diff) NEAR(v, off, 0.15);  // up to one common shift, which changes no decision
  }
  // Adversarial prototype cancellation & deletion-order permutation invariance:
  // 1,000 copies of (0.7, 0.7, 0, ...) in class 0 + near-cancelling e_1 and (-1 + 2^-19) e_1 in both classes.
  {
    LiveHead fresh(64), del_fwd(64), del_rev(64);
    uint32_t idc;
    for (int c = 0; c < 2; ++c) {
      CHECK(fresh.add_class(&idc) == Status::kOk && del_fwd.add_class(&idc) == Status::kOk && del_rev.add_class(&idc) == Status::kOk);
    }
    std::vector<float> bulk(64, 0.f), e1(64, 0.f), e1_neg(64, 0.f);
    bulk[0] = 0.7f; bulk[1] = 0.7f;
    e1[0] = 1.f;
    e1_neg[0] = -1.f + std::ldexp(1.f, -19);
    std::vector<uint64_t> bulk_fwd(1000), bulk_rev(1000);
    for (int i = 0; i < 1000; ++i) {
      CHECK(del_fwd.append(bulk.data(), 1.f, 0, &bulk_fwd[i]) == Status::kOk);
      CHECK(del_rev.append(bulk.data(), 1.f, 0, &bulk_rev[i]) == Status::kOk);
    }
    for (uint32_t c = 0; c < 2; ++c) {
      uint64_t tmp;
      CHECK(fresh.append(e1.data(), 1.f, c, &tmp) == Status::kOk && fresh.append(e1_neg.data(), 1.f, c, &tmp) == Status::kOk);
      CHECK(del_fwd.append(e1.data(), 1.f, c, &tmp) == Status::kOk && del_fwd.append(e1_neg.data(), 1.f, c, &tmp) == Status::kOk);
      CHECK(del_rev.append(e1.data(), 1.f, c, &tmp) == Status::kOk && del_rev.append(e1_neg.data(), 1.f, c, &tmp) == Status::kOk);
    }
    CHECK(fresh.compact().converged && del_fwd.compact().converged && del_rev.compact().converged);
    for (int i = 0; i < 1000; ++i) {
      CHECK(del_fwd.unlearn(bulk_fwd[i]) == Status::kOk);
      CHECK(del_rev.unlearn(bulk_rev[999 - i]) == Status::kOk);
    }
    const auto rep_fwd = del_fwd.compact();
    const auto rep_rev = del_rev.compact();
    CHECK(rep_fwd.converged && rep_rev.converged);
    const auto tc_fwd = true_certificate(del_fwd), tc_rev = true_certificate(del_rev);
    CHECK(rep_fwd.certificate >= tc_fwd.first && rep_rev.certificate >= tc_rev.first);
    std::vector<float> wf(65), wd1(65), wd2(65);
    double err_fwd = 0.0, err_rev = 0.0;
    for (uint32_t c = 0; c < 2; ++c) {
      fresh.weights(c, wf.data());
      del_fwd.weights(c, wd1.data());
      del_rev.weights(c, wd2.data());
      for (uint32_t j = 0; j < 65; ++j) {
        err_fwd += double(wd1[j] - wf[j]) * double(wd1[j] - wf[j]);
        err_rev += double(wd2[j] - wf[j]) * double(wd2[j] - wf[j]);
      }
    }
    CHECK(std::sqrt(err_fwd) <= rep_fwd.certificate && std::sqrt(err_fwd) < 1e-4);
    CHECK(std::sqrt(err_rev) <= rep_rev.certificate && std::sqrt(err_rev) < 1e-4);
  }
  // Sub-epsilon bias cancellation regression (restored biases +-2^-60 must never yield certificate < actual distance).
  {
    LiveHead::Config cfg;
    cfg.lambda = 1.f;
    LiveHead sub(64, cfg);
    uint32_t idc;
    CHECK(sub.add_class(&idc) == Status::kOk && sub.add_class(&idc) == Status::kOk);
    std::vector<float> w0(65, 0.f), w1(65, 0.f), e1(64, 0.f);
    w0[64] = std::ldexp(1.f, -60);
    w1[64] = -std::ldexp(1.f, -60);
    e1[0] = 1.f;
    CHECK(sub.set_weights(0, w0.data()) == Status::kOk && sub.set_weights(1, w1.data()) == Status::kOk);
    CHECK(sub.restore(e1.data(), 1.f, 0, 1) == Status::kOk && sub.restore(e1.data(), 1.f, 1, 2) == Status::kOk);
    CHECK(sub.resume(2, 0) == Status::kOk);
    const auto rep = sub.compact();
    std::vector<float> r0(65), r1(65);
    sub.weights(0, r0.data());
    sub.weights(1, r1.data());
    double dist2 = 0.0;
    for (int j = 0; j < 65; ++j) dist2 += double(r0[j]) * r0[j] + double(r1[j]) * r1[j];
    CHECK(rep.certificate >= std::sqrt(dist2));
  }
}

// ---- gate ----------------------------------------------------------------------------------------------------------

static void test_gate() {
  const float inf = std::numeric_limits<float>::infinity();
  // Small samples: the index is negative here; reading errors[-1] gave 7-8% wrong direct runs in Round 2.
  for (size_t n : {0u, 1u, 10u, 48u}) CHECK(risk_threshold({}, n, 0.02) == inf && risk_threshold({0.9f, 0.5f}, n, 0.02) == inf);
  CHECK(risk_threshold({}, 49, 0.02) == 0.f);
  CHECK(risk_threshold({0.3f, 0.9f, 0.5f}, 49, 0.02) == 0.9f);
  CHECK(risk_threshold({0.3f, 0.9f, 0.5f}, 99, 0.02) == 0.5f);
  CHECK(risk_threshold({0.3f, 0.9f, 0.5f}, 1000, 0.02) == 0.f);
  CHECK(conformal_quantile({}, 0.05) == inf && conformal_quantile(std::vector<float>(18, 0.1f), 0.05) == inf);
  CHECK(conformal_quantile(std::vector<float>(19, 0.1f), 0.05) == 0.1f);
  {  // E[run and wrong] <= alpha, on average over calibration samples
    double risk = 0, runs = 0;
    const int reps = 3000;
    for (int r = 0; r < reps; ++r) {
      std::vector<float> e;
      const size_t n = 60 + rnd(200);
      const auto draw = [&](bool* wrong) { const float c = float(rnd(100000)) / 1e5f; *wrong = float(rnd(100000)) / 1e5f > 0.55f + 0.45f * c; return c; };
      for (size_t i = 0; i < n; ++i) { bool w; const float c2 = draw(&w); if (w) e.push_back(c2); }
      const float t = risk_threshold(e, n, 0.05);
      for (int i = 0; i < 50; ++i) { bool w; const float c2 = draw(&w); risk += c2 > t && w; runs += c2 > t; }
    }
    CHECK(risk / (reps * 50.0) <= 0.0515 && runs > 0);
  }
  RiskController rc(0.02, 100, 200);
  for (int i = 0; i < 99; ++i) rc.record(0.5f, true);
  CHECK(rc.threshold() == inf);
  rc.record(0.5f, true);
  CHECK(rc.threshold() == 0.f);
  for (int i = 0; i < 20; ++i) rc.record(0.8f, false);
  CHECK(rc.threshold() == 0.8f);
  for (float bad : {std::numeric_limits<float>::quiet_NaN(), inf, -0.1f, 1.1f}) CHECK(!rc.record(bad, false));
  for (int i = 0; i < 200; ++i) CHECK(rc.record(0.5f, true));
  CHECK(rc.threshold() == 0.f && rc.outcomes() == 200);  // old outcomes leave the window

  // Energy: independent of a shift that changes no probability; at least radius * T * log k; zero for one tool.
  std::vector<float> l(40), m(40), p(40), q(40);
  for (float& v : l) v = 3.f * gauss();
  for (size_t i = 0; i < 40; ++i) m[i] = l[i] - 6.f;
  const Scores a = score(l.data(), 40, 1.3f, p.data()), b = score(m.data(), 40, 1.3f, q.data());
  NEAR(a.energy, b.energy, 1e-4);
  NEAR(a.p1, b.p1, 1e-5);
  CHECK(a.energy >= 1.3f * 0.5f * std::log(40.f));
  NEAR(std::accumulate(p.begin(), p.end(), 0.0), 1.0, 1e-5);
  CHECK(score(l.data(), 1, 1.f, p.data()).energy == 0.f && p[0] == 1.f);
  for (size_t k : {2u, 7u, 8u, 9u, 40u}) {  // against the definition, across the vector and the scalar part
    double mx = -1e30, mean = 0, sum = 0;
    for (size_t i = 0; i < k; ++i) { mx = std::max(mx, double(l[i])); mean += double(l[i]) / double(k); }
    for (size_t i = 0; i < k; ++i) sum += std::exp(2 * (double(l[i]) - mx));
    const Scores z = score(l.data(), k, 1.f, p.data());
    NEAR(z.energy, mx - mean + 0.5 * std::log(sum), 1e-5);
    CHECK(double(l[z.best]) == mx);
    for (size_t i = 0; i < k; ++i) NEAR(p[i], std::exp(2 * (double(l[i]) - mx)) / sum, 1e-6);
  }
  for (size_t k : {1u, 3u, 8u, 40u}) {  // no logit equals the maximum: the search for it must still end inside the array
    std::vector<float> bad(k, std::numeric_limits<float>::quiet_NaN());
    CHECK(score(bad.data(), k, 1.f, p.data()).best < k);
  }
  CHECK(shot_bucket(1) == 0 && shot_bucket(2) == 1 && shot_bucket(4) == 2 && shot_bucket(5) == 3 && shot_bucket(11) == 4 && shot_bucket(500) == 5);

  const Negation::Kind none = Negation::kNone, contrast = Negation::kContrast, directive = Negation::kDirective;
  struct { const char* text; Negation::Kind kind; const char* b; } cases[] = {  // b: second clause, or null if there is no cut
      {"don't cancel the flight, book a hotel", directive, " book a hotel"},
      {"Don\xE2\x80\x99t cancel the flight, book a hotel", directive, " book a hotel"},
      {"please do not call mom but play music", directive, "but play music"},
      {"i'm not asking you to pay, just show the bill", directive, " just show the bill"},
      {"never call me again", directive, nullptr},
      {"play jazz and don't stop the timer", directive, nullptr},
      {"check my balance instead of paying", contrast, "instead of paying"},
      {"show the balance rather than pay it", contrast, "rather than pay it"},
      {"can i use oil instead of vinegar", contrast, "instead of vinegar"},
      {"don't use oil instead of vinegar", directive, "instead of vinegar"},
      {"i can transfer my 401k, but don't know how", none, nullptr},
      {"dont understand why transfer failed", none, nullptr},
      {"i requested a refund, and never received it", none, nullptr},
      {"don't forget to call mom", none, nullptr},
      {"my card isn't working, what now", none, nullptr},
      {"i do not know my pin", none, nullptr},
      {"why was my card not accepted", none, nullptr},
      {"don't", none, nullptr},
      {"instead", none, nullptr},
      {"飛行機ではなくホテルを予約して", contrast, "ホテルを予約して"},
      {"アラームじゃなくてタイマーをかけて", contrast, "タイマーをかけて"},
      {"音楽をかけるのはやめてニュースを読んで", directive, "ニュースを読んで"},
      {"まだ予約しないで", directive, nullptr},
      {"カードが使えない", none, nullptr},
      // Courtesy behind or before the only clause is no second clause.
      {"don't cancel the flight, please", directive, nullptr},
      {"please don't cancel the flight. Thank you!", directive, nullptr},
      {"no, don't cancel the flight", directive, nullptr},
      {"hey, please don't call mom, ok? \xF0\x9F\x99\x8F", directive, nullptr},
      {"no, don't cancel the flight, book a hotel", directive, " book a hotel"},
      {"thanks, but don't cancel it, just move it to 9", directive, " just move it to 9"},
      {"book a hotel, don't book a flight, please", directive, " don't book a flight, please"},
      {"解約しないで。", directive, nullptr},
      {"解約しないでください", directive, nullptr},
      {"解約しないでくださいね！", directive, nullptr},
      {"解約しないで下さい。", directive, nullptr},
      {"解約しないでもらえますか？", directive, nullptr},
      {"解約しないで頂けますでしょうか", directive, nullptr},
      {"解約しないで欲しいです", directive, nullptr},
      {"返金するのはやめてくださいね。", directive, nullptr},
      {"すみません、しないでください", directive, nullptr},
      {"解約しないでください。返金してください", directive, "返金してください"},
      {"解約しないで、配送状況を教えて", directive, "配送状況を教えて"},
      {"解約ではなく返金をお願いします", contrast, "返金をお願いします"},
      {"", none, nullptr}};
  for (const auto& t : cases) {
    const Negation n = find_negation(t.text, std::strlen(t.text));
    const bool ok = n.kind == t.kind && n.cut == (t.b != nullptr) && (!t.b || std::string(t.text + n.b_begin) == t.b);
    CHECK(ok);
    if (!ok) std::printf("    \"%s\" kind %d cut %d\n", t.text, n.kind, n.cut);
  }
  // IEEE-754 FMA-contracted vs. separately rounded conformal rank guards (Propositions 5 & 6):
  // 1) Adversarial shifted-integer boundary inputs satisfy the universal conservative slack bounds in every compiler mode.
  {
    const std::vector<float> errs4 = {1.0f, 0.75f, 0.50f, 0.25f};
    const double alpha_bnd = 0.39999999980000001;  // (4+1)*alpha ~ 2 - 1e-9
    const float thr4 = risk_threshold(errs4, 4, alpha_bnd);
    const int k_eff4 = std::isinf(thr4) ? 0 : (thr4 >= 1.0f ? 1 : (thr4 >= 0.75f ? 2 : 3));
    CHECK(double(k_eff4) <= 5.0 * alpha_bnd + 1.002e-9);

    std::vector<float> sc34(34);
    for (int i = 0; i < 34; ++i) sc34[size_t(i)] = float(i + 1);
    const double eps_bnd = 0.08571428568571432;  // 35*(1 - eps) ~ 32 + 1e-9
    const float q34 = conformal_quantile(sc34, eps_bnd);
    CHECK(double(q34) >= 35.0 * (1.0 - eps_bnd) - 1.002e-9);

    const double eps_sc_bnd = 0.066666666666599997;  // 15*eps ~ 1 - 1e-12
    const size_t r14 = size_t(std::floor(double(14 + 1) * eps_sc_bnd + 1e-12));
    CHECK(double(r14) <= 15.0 * eps_sc_bnd + 2.0e-12);
  }
  // 2) Exact integer-arithmetic parity for small-denominator rational levels (including 0.02, 0.03, 0.05, 1/3, 1/7).
  {
    const std::pair<uint64_t, uint64_t> rats[] = {{1, 50}, {3, 100}, {1, 20}, {1, 10}, {3, 20}, {1, 3}, {1, 7}};
    for (const auto& pq : rats) {
      const double lv = double(pq.first) / double(pq.second);
      for (size_t n = 1; n <= 256; ++n) {
        const uint64_t k_exact = (pq.first * uint64_t(n + 1)) / pq.second;
        std::vector<float> errs(n);
        for (size_t i = 0; i < n; ++i) errs[i] = float(n - i) / float(n + 1);
        const float thr = risk_threshold(errs, n, lv);
        if (k_exact == 0) {
          CHECK(std::isinf(thr));
        } else {
          CHECK(thr == errs[size_t(k_exact - 1)]);
        }
        const uint64_t r_exact = (pq.first * uint64_t(n + 1)) / pq.second;
        const size_t r_fp = size_t(std::floor(double(n + 1) * lv + 1e-12));
        CHECK(r_fp == size_t(r_exact));
      }
    }
  }
}

// ---- router --------------------------------------------------------------------------------------------------------

struct World {  // a tiny language: a table built from its own features, random rows
  std::vector<std::vector<std::string>> say;
  std::vector<uint8_t> base, delta;
  World() {
    const std::vector<std::vector<std::string>> verb = {{"transfer", "move", "send", "wire"}, {"book", "reserve", "order", "get"}, {"play", "start", "put on", "queue"}, {"cancel", "drop", "delete", "stop"},
                                                        {"show", "check", "tell me", "what is"}, {"translate", "say", "convert", "spell"}, {"remind me about", "note", "remember", "write down"}, {"turn off", "dim", "switch", "lower"}};
    const std::vector<std::vector<std::string>> noun = {{"money", "funds", "200 dollars", "cash"}, {"a table", "a flight", "a hotel", "a taxi"}, {"music", "the radio", "a podcast", "some jazz"}, {"the meeting", "my order", "the alarm", "the trip"},
                                                        {"the weather", "my balance", "the time", "the score"}, {"this word", "hello", "the sentence", "good night"}, {"the dentist", "milk", "her birthday", "the bill"}, {"the lights", "the lamp", "the heater", "the volume"}};
    const std::vector<std::string> tail = {"", " please", " now", " for me", " today", " again", " tomorrow", " right away"};
    for (size_t c = 0; c < verb.size(); ++c) {
      say.emplace_back();
      for (const auto& v : verb[c]) for (const auto& n : noun[c]) for (const auto& t : tail) say.back().push_back(v + " " + n + t);
      detail::shuffle(say.back(), g_rng);
    }
    std::map<uint64_t, uint32_t> count;
    size_t docs = 0;
    for (const auto& v : say) for (const auto& s : v) { ++docs; auto k = scan(s); k.erase(std::unique(k.begin(), k.end()), k.end()); for (uint64_t x : k) ++count[x]; }
    std::vector<uint64_t> keys;
    std::vector<float> rows;
    const uint32_t dim = 256;
    for (const auto& e : count) {
      keys.push_back(e.first);
      const float idf = std::log(float(docs + 1) / float(e.second));
      for (uint32_t j = 0; j < dim; ++j) rows.push_back(idf * gauss() / 16.f);
    }
    CHECK(build_base(BaseSpec(), keys, rows, std::vector<float>(dim, 0.f), &base) == Status::kOk);
    const Image m(base);
    BaseTable b;
    CHECK(parse_base(m.blob.data(), m.blob.size(), &b) == Status::kOk);
    std::vector<uint64_t> dk(keys.begin(), keys.begin() + 50);
    CHECK(compile_delta(b, dk, random_rows(50, dim), nullptr, &delta) == Status::kOk);
  }
  std::shared_ptr<const Table> table(bool with_delta = false) const {
    Status st;
    auto t = Table::make(std::make_shared<Blob>(Blob::copy_of(base.data(), base.size())), with_delta ? Blob::copy_of(delta.data(), delta.size()) : Blob(), &st);
    CHECK(st == Status::kOk && t);
    return t;
  }
};

static void teach(Router& r, const World& w, size_t shots, std::vector<uint64_t>* ids = nullptr) {
  for (uint32_t c = 0; c < w.say.size(); ++c) {
    uint32_t tool;
    CHECK(r.register_route("", 0, {}, &tool) == Status::kOk && tool == c);
  }
  for (uint32_t c = 0; c < w.say.size(); ++c)
    for (size_t i = 0; i < shots; ++i) {
      uint64_t id;
      CHECK(r.append(w.say[c][i].data(), w.say[c][i].size(), c, &id) == Status::kOk);
      if (ids) ids->push_back(id);
    }
  CHECK(r.compact().converged);
}
static bool same(const Decision& a, const Decision& b) {  // everything but the epoch
  Decision x = a, y = b;
  x.epoch = y.epoch = 0;
  return std::memcmp(&x, &y, sizeof x) == 0;
}

static void test_router() {
  const World w;
  Router::Options opt;
  opt.audit_rate = 0.f;
  Router r(w.table(), opt);
  std::unique_ptr<RouteScratch> s(new RouteScratch(5));
  Decision d;
  r.route("play music", 10, *s, &d);
  CHECK(d.action == uint32_t(Action::kAbstain) && (d.flags & kFlagNoTools));
  teach(r, w, 14);
  r.calibrate();
  CHECK(r.policy().calibrated && !r.policy().weak_energy && r.policy().energy_min > 0.f);
  r.route("漢字", 6, *s, &d);
  CHECK(d.action == uint32_t(Action::kAbstain));
  r.route("", 0, *s, &d);
  CHECK(d.action != uint32_t(Action::kDirect));

  size_t right = 0, listed = 0, n = 0, direct = 0;
  for (size_t i = 14; n < 100; ++i)
    for (uint32_t c = 0; c < w.say.size() && n < 100; ++c, ++n) {
      const std::string& t = w.say[c][i];
      r.route(t.data(), t.size(), *s, &d);
      CHECK(d.action != uint32_t(Action::kDirect));  // warm-up: nothing runs before 100 labelled outcomes
      right += d.n_tools > 0 && d.tools[0] == c;
      listed += std::find(d.tools, d.tools + d.n_tools, uint16_t(c)) != d.tools + d.n_tools;
      CHECK(d.calibration == 1 && r.record_outcome(d, d.n_tools > 0 && d.tools[0] == c) == true);
    }
  for (uint32_t c = 0; c < w.say.size(); ++c)
    for (size_t i = 60; i < 100; ++i) {
      r.route(w.say[c][i].data(), w.say[c][i].size(), *s, &d);
      direct += d.action == uint32_t(Action::kDirect);
      if (d.action == uint32_t(Action::kDirect)) CHECK(d.n_tools == 1 && (d.flags & ~kFlagWeakScope) == 0);
      CHECK(d.calibration == 0 && !r.record_outcome(d, true));  // audits are off: no label may be used any more
    }
  CHECK(right >= n * 8 / 10 && listed >= right && direct > 160);  // 88 to 99 of 100 over 21 seeds

  // Guards.
  // Negation, on every ordered pair of tools. What must happen follows from how the two halves route on their own.
  size_t pairs = 0, abstained = 0, rescued = 0;
  for (uint32_t a = 0; a < w.say.size(); ++a)
    for (uint32_t b = 0; b < w.say.size(); ++b)
      for (size_t i = 20; i < 24; ++i)
        for (int form = 0; form < 2; ++form) {
          const std::string t = form ? w.say[b][i] + " instead of " + w.say[a][i + 4] : "don't " + w.say[a][i] + ", " + w.say[b][i];
          const Negation n = find_negation(t.data(), t.size());
          // Documented miss: "don't get a taxi" reads like "I don't get why", "don't remember milk" like "I don't remember".
          const bool state_verb = !form && (w.say[a][i].compare(0, 4, "get ") == 0 || w.say[a][i].compare(0, 9, "remember ") == 0);
          CHECK(state_verb ? n.kind == Negation::kNone : n.cut && n.kind == (form ? Negation::kContrast : Negation::kDirective));
          if (state_verb) continue;
          Decision left, right_;
          r.route(t.data(), n.a_end, *s, &left);
          r.route(t.data() + n.b_begin, t.size() - n.b_begin, *s, &right_);
          r.route(t.data(), t.size(), *s, &d);
          const bool two = left.n_tools && right_.n_tools && left.tools[0] != right_.tools[0];
          if (d.flags & kFlagOutOfScope) {  // only if the halves do not settle it
            CHECK(!two && d.action == uint32_t(Action::kAbstain) && d.n_tools == 0);
            ++abstained;
            continue;
          }
          rescued += two && d.energy < r.policy().energy_min;
          CHECK(((d.flags & kFlagNegation) != 0) == (two || !form));  // a contrast inside one request is not a negation
          if (d.flags & kFlagNegation) CHECK(d.action == uint32_t(Action::kShortlist) && d.confidence == 0.f);
          if (two) CHECK(!(d.flags & (kFlagYoungTool | kFlagArgsUnresolved | kFlagListCut)));  // they would speak about another list
          if (two) CHECK(d.n_tools == 2 && std::set<uint16_t>({d.tools[0], d.tools[1]}) == std::set<uint16_t>({left.tools[0], right_.tools[0]}));
          pairs += two;
        }
  CHECK(pairs > 200);
  CHECK(!g_default_seed || (abstained > 0 && rescued > 0));  // the default data takes all three paths
  uint32_t tool;
  CHECK(r.register_route("request money", 13, {kSameTypeArgs, 0}, &tool) == Status::kOk && tool == 8);
  // A registration that fails changes nothing: neither the tools, nor the numbering, nor the converse tool.
  {
    const auto same_state = r.save();
    tool = 555;
    uint64_t id = 555;
    for (const RouteInfo& bad : {RouteInfo{0, 77}, RouteInfo{0, -2}, RouteInfo{0, -999}, RouteInfo{0, 9}, RouteInfo{0, 0}, RouteInfo{0, 8}})  // unknown, negative, itself, already paired
      CHECK(r.register_route("play music", 10, bad, &tool, &id) == Status::kInvalidArgument);
    CHECK(r.register_route("   ", 3, {0, 1}, &tool, &id) == Status::kInvalidArgument && r.register_route("漢字", 6, {}, &tool, &id) == Status::kInvalidArgument);
    CHECK(tool == 555 && id == 555 && r.head().classes() == 9 && r.save() == same_state);
  }
  size_t mine = 20;  // a text that goes to tool 0
  for (; mine < 100; ++mine) { r.route(w.say[0][mine].data(), w.say[0][mine].size(), *s, &d); if (d.n_tools && d.tools[0] == 0) break; }
  CHECK((d.flags & kFlagArgsUnresolved) && d.action == uint32_t(Action::kShortlist) && std::find(d.tools, d.tools + d.n_tools, uint16_t(8)) != d.tools + d.n_tools);
  CHECK(r.remove_route(8) == Status::kOk);
  r.route(w.say[0][mine].data(), w.say[0][mine].size(), *s, &d);
  CHECK(!(d.flags & kFlagArgsUnresolved));

  // Batch = one by one; saved and loaded = the same head.
  std::string all;
  std::vector<uint32_t> off{0};
  for (uint32_t c = 0; c < 8; ++c) for (size_t i = 100; i < 110; ++i) { all += w.say[c][i]; off.push_back(uint32_t(all.size())); }
  std::vector<Decision> batch(off.size() - 1);
  CHECK(r.route_batch(all.data(), off.data(), batch.size(), *s, batch.data()) == Status::kOk);
  {  // offsets that decrease anywhere, or null pointers: an error, and no decision is written
    std::vector<Decision> untouched(3);
    std::memset(static_cast<void*>(untouched.data()), 0x5A, sizeof(Decision) * 3);
    const auto was = untouched;
    const uint32_t down[] = {10, 4, 20, 30}, late[] = {0, 4, 9, 8};
    for (const uint32_t* o : {down, late, static_cast<const uint32_t*>(nullptr)}) CHECK(r.route_batch(all.data(), o, 3, *s, untouched.data()) == Status::kInvalidArgument);
    CHECK(r.route_batch(nullptr, off.data(), 3, *s, untouched.data()) == Status::kInvalidArgument && r.route_batch(all.data(), off.data(), 3, *s, nullptr) == Status::kInvalidArgument);
    CHECK(std::memcmp(untouched.data(), was.data(), sizeof(Decision) * 3) == 0);
    CHECK(r.route_batch(nullptr, nullptr, 0, *s, nullptr) == Status::kOk);
  }
  Router copy(w.table(), opt);
  const auto file = r.save();
  CHECK(copy.load(Blob::copy_of(file.data(), file.size())) == Status::kOk);
  CHECK(copy.load(Blob::copy_of(file.data(), file.size())) == Status::kInvalidArgument);
  for (size_t i = 0; i < batch.size(); ++i) {
    r.route(all.data() + off[i], off[i + 1] - off[i], *s, &d);
    CHECK(same(d, batch[i]));
    copy.route(all.data() + off[i], off[i + 1] - off[i], *s, &d);
    CHECK(d.p1 == batch[i].p1 && d.energy == batch[i].energy && d.radius == batch[i].radius && d.action != uint32_t(Action::kDirect));  // bit for bit
  }
  Router other(w.table(true), opt);
  CHECK(other.load(Blob::copy_of(file.data(), file.size())) == Status::kDigestMismatch);  // vectors of another table
  auto broken = file;
  broken[file.size() / 2] ^= 1;
  Router fresh(w.table(), opt);
  CHECK(fresh.load(Blob::copy_of(broken.data(), broken.size())) == Status::kCorrupt);

  // Routing never allocates: short, long, negated, batch.
  std::string big;
  while (big.size() < 200000) big += w.say[rnd(8)][rnd(100)] + ". ";
  r.route(big.data(), big.size(), *s, &d);
  CHECK(d.action != uint32_t(Action::kDirect) || d.n_tools == 1);
  const std::string neg = "don't " + w.say[3][20] + ", " + w.say[2][20];
  const size_t before = t_allocations;
  for (int i = 0; i < 50; ++i) r.route(w.say[1][size_t(i)].data(), w.say[1][size_t(i)].size(), *s, &d);
  r.route(neg.data(), neg.size(), *s, &d);
  r.route(big.data(), big.size(), *s, &d);
  r.route_batch(all.data(), off.data(), batch.size(), *s, batch.data());
  CHECK(t_allocations == before);

  // One tool: p1 is 1 for every text, so nothing may run directly.
  Router one(w.table(), opt);
  CHECK(one.register_route("play music", 10, {}, &tool) == Status::kOk);
  for (size_t i = 0; i < 6; ++i) one.learn(w.say[2][i].data(), w.say[2][i].size(), 0, nullptr);
  one.calibrate();
  for (int i = 0; i < 200; ++i) { one.route("cancel my order", 15, *s, &d); one.record_outcome(d, true); }
  one.route("cancel my order", 15, *s, &d);
  CHECK(d.action == uint32_t(Action::kShortlist) && d.confidence == 0.f);

  // Audits: about the chosen share, and only audited decisions stay eligible after the warm-up.
  opt.audit_rate = 0.2f;
  Router aud(w.table(), opt);
  teach(aud, w, 12);
  aud.calibrate();
  size_t eligible = 0;
  for (int i = 0; i < 120; ++i) { const auto& t = w.say[size_t(i % 8)][size_t(20 + i / 8)]; aud.route(t.data(), t.size(), *s, &d); aud.record_outcome(d, d.n_tools > 0 && d.tools[0] == i % 8); }
  for (int i = 0; i < 4000; ++i) { const auto& t = w.say[size_t(i % 8)][size_t(i % 90)]; aud.route(t.data(), t.size(), *s, &d); eligible += d.calibration; CHECK(!(d.calibration && d.action == uint32_t(Action::kDirect))); }
  CHECK(eligible > 650 && eligible < 950);

  // Tool subset for a gateway.
  const char* defs[] = {"{\"name\":\"a\"}", "{\"name\":\"b\"}", "{\"name\":\"c\"}"};
  Decision pick{};
  pick.n_tools = 2;
  pick.tools[0] = 2;
  char buf[64];
  const size_t need = write_tools_json(pick, defs, 3, buf, sizeof buf);
  CHECK(std::string(buf) == "[{\"name\":\"c\"},{\"name\":\"a\"}]" && need == std::strlen(buf));
  CHECK(write_tools_json(pick, defs, 3, buf, 8) == need && std::strlen(buf) < 8);
  CHECK(write_tools_json(pick, defs, 2, buf, sizeof buf) == 0 && buf[0] == 0);  // tool 2 has no definition here
  pick.n_tools = 0;
  write_tools_json(pick, defs, 3, buf, sizeof buf);
  CHECK(std::string(buf) == "[]");
  CHECK(write_tools_json(pick, nullptr, 0, nullptr, 16) == 2);
  pick.n_tools = 1;
  pick.tools[0] = 0;
  CHECK(write_tools_json(pick, nullptr, 3, buf, sizeof buf) == 0 && write_tools_json(pick, defs, 3, nullptr, 16) == std::strlen("[{\"name\":\"a\"}]"));

  // Structured OpenAI / MCP JSON tool-schema extraction and registration.
  const char* oa_schema =
      "{\"type\":\"function\",\"function\":{\"name\":\"transfer_funds\",\"description\":\"Move cash between accounts\","
      "\"parameters\":{\"type\":\"object\",\"properties\":{\"targetAccount\":{\"type\":\"string\"},\"amount_usd\":{\"type\":\"number\"}},"
      "\"required\":[\"targetAccount\"],\"additionalProperties\":false}}}";
  char extracted[256];
  const size_t ext_len = extract_schema_text(oa_schema, std::strlen(oa_schema), extracted, sizeof extracted);
  CHECK(ext_len > 0 && std::string(extracted) == "transfer funds. Move cash between accounts");
  extract_schema_text(oa_schema, std::strlen(oa_schema), extracted, sizeof extracted, kSchemaTool | kSchemaParams);
  CHECK(std::string(extracted) == "transfer funds. Move cash between accounts. target Account. amount usd");
  // Regression: "parameters" (with nested "properties") appearing BEFORE "name" and "description" in JSON key order,
  // and deep nesting (> kMaxDepth = 64) closing back to top-level tool fields.
  const char* params_first =
      "{\"type\":\"function\",\"function\":{\"parameters\":{\"type\":\"object\",\"properties\":{\"amount\":{\"type\":\"number\","
      "\"description\":\"param desc\"},\"ccy\":{\"enum\":[\"USD\",\"JPY\"]}}},\"name\":\"send_money\",\"description\":\"Wire cash\"}}";
  extract_schema_text(params_first, std::strlen(params_first), extracted, sizeof extracted, kSchemaTool);
  CHECK(std::string(extracted) == "send money. Wire cash");
  extract_schema_text(params_first, std::strlen(params_first), extracted, sizeof extracted, kSchemaDefault);
  CHECK(std::string(extracted) == "USD. JPY. send money. Wire cash");
  {
    std::string deep = "{\"meta\":";
    for (int i = 0; i < 72; ++i) deep += "{\"a\":";
    deep += "1";
    for (int i = 0; i < 72; ++i) deep += "}";
    deep += ",\"name\":\"deepTool\",\"description\":\"After 72 levels\"}";
    extract_schema_text(deep.data(), deep.size(), extracted, sizeof extracted);
    CHECK(std::string(extracted) == "deep Tool. After 72 levels");
  }
  CHECK(extract_schema_text("{}", 2, extracted, sizeof extracted) == 0 && extracted[0] == 0);
  const auto schema_text = [&](const std::string& j, uint32_t parts) {
    char o[256];
    const std::unique_ptr<char[]> exact(new char[j.size() + 1]);
    std::memcpy(exact.get(), j.data(), j.size());
    const size_t n = extract_schema_text(exact.get(), j.size(), o, sizeof o, parts);
    CHECK(n == std::strlen(o) && extract_schema_text(exact.get(), j.size(), nullptr, 0, parts) == n);
    return std::string(o);
  };
  constexpr uint32_t kAllParts = kSchemaTool | kSchemaParams | kSchemaEnums;
  const std::string nested =
      R"({"name":"getHTTPReport_v2","description":"A \"b\"\n\u98db \uD83D\uDE00.","inputSchema":{"type":"object","description":"no parameter","properties":{)"
      R"("name":{"type":"string","description":"not the tool"},"who":{"type":"object","properties":{"properties":{"enum":["first_class",7,"eco"]}}},)"
      R"("list":{"type":"array","items":{"type":"object","properties":{"unit":{"const":"kg"}}}},"after":{"enum":[]}},"required":["who"]}})";
  CHECK(schema_text(nested, kSchemaTool) == "get HTTP Report v2. A \"b\" \xE9\xA3\x9B \xF0\x9F\x98\x80. no parameter");
  CHECK(schema_text(nested, kSchemaParams) == "name. who. properties. list. unit. after" && schema_text(nested, kSchemaEnums) == "first class. eco. kg");
  CHECK(schema_text(nested, kSchemaDefault) == schema_text(nested, kSchemaTool) + ". first class. eco. kg");
  CHECK(schema_text(R"({"name":"a","description":"cut \u12)", kAllParts) == "a. cut " && schema_text(R"({"name":"a","description":"x\uD83Dy\uDE00z\)", kAllParts) == "a. x y z");
  for (const char* j : {"", "[]", "{\"name\"", "\"name\"", "{\"name\":1}", "}]", "{\"name\":\"\"}"}) CHECK(schema_text(j, kAllParts).empty());
  for (size_t cut = 0; cut <= nested.size(); ++cut) schema_text(nested.substr(0, cut), kAllParts);
  const std::string whole = schema_text(nested, kAllParts);
  for (size_t cap = 0; cap < whole.size() + 3; ++cap) {
    char o[256];
    std::memset(o, '#', sizeof o);
    CHECK(extract_schema_text(nested.data(), nested.size(), o, cap, kAllParts) == whole.size() && o[cap] == '#');
    if (cap) { const size_t n = std::strlen(o); CHECK(n < cap && whole.compare(0, n, o) == 0 && (n == whole.size() || (uint8_t(whole[n]) & 0xC0) != 0x80)); }
  }
  uint32_t json_tool = 0;
  uint64_t json_ex = 0;
  CHECK(r.register_route_json(oa_schema, std::strlen(oa_schema), {}, &json_tool, &json_ex) == Status::kOk && json_ex > 0);
  CHECK(r.register_route_json("{}", 2, {}, &json_tool, &json_ex) == Status::kInvalidArgument);
  // Array-style parameters (MCP / ToolRet-Customized) do not leak parameter names or descriptions into kSchemaTool.
  const std::string arr_schema = R"({"name":"searchFlights","description":"Find airline flights.","parameters":[{"name":"limit","description":"max rows","enum":["oneway","roundtrip"]}]})";
  CHECK(schema_text(arr_schema, kSchemaTool) == "search Flights. Find airline flights.");
  CHECK(schema_text(arr_schema, kSchemaDefault) == "search Flights. Find airline flights. oneway. roundtrip");
  // Full-catalog rank() and split-conformal calibrate_heldout() on multi-tool queries.
  {
    RouteScratch rs;
    uint32_t top_ids[16] = {0};
    float top_scores[16] = {0.f};
    const size_t nr = r.rank(w.say[0][1].data(), w.say[0][1].size(), rs, top_ids, top_scores, 8);
    CHECK(nr == 8 && top_scores[0] >= top_scores[1] && top_scores[1] >= top_scores[2]);
    CHECK(r.rank("   ", 3, rs, top_ids, top_scores, 8) == 0);
    std::vector<Router::HeldoutTextQuery> hq;
    std::vector<std::array<uint32_t, 2>> golds;
    golds.reserve(40);
    for (uint32_t c = 0; c < 8; ++c) {
      for (int m = 0; m < 5; ++m) {
        golds.push_back({c, (c + 1) % 8});
        hq.push_back({w.say[c][m].data(), w.say[c][m].size(), golds.back().data(), 2});
      }
    }
    CHECK(r.calibrate_heldout(hq.data(), hq.size(), 0.05, 0.025) == Status::kOk);
    CHECK(r.policy().calibrated == 1 && r.policy().set_quantile[0] >= 0.f && r.policy().set_quantile[0] <= 1.f);
    CHECK(r.calibrate_clauses_heldout(hq.data(), hq.size(), 0.05, 0.025) == Status::kOk);
    const std::string multi_q = w.say[0][1] + " and then " + w.say[3][2];
    uint32_t cl_tools[16] = {0};
    float cl_probs[16] = {0.f};
    bool cl_abs = true;
    const size_t ncl = r.route_clauses(multi_q.data(), multi_q.size(), rs, cl_tools, cl_probs, 16, &cl_abs);
    CHECK(!cl_abs && ncl >= 2 && cl_probs[0] >= cl_probs[1]);
    // 3-way exact tie regression (p = 1/3 FP32 rounding must never drop qualifying gold tools under Proposition 4).
    Router tie_r(w.table());
    uint32_t t0, t1, t2;
    CHECK(tie_r.register_route(w.say[0][0].data(), w.say[0][0].size(), {}, &t0) == Status::kOk);
    CHECK(tie_r.register_route(w.say[0][0].data(), w.say[0][0].size(), {}, &t1) == Status::kOk);
    CHECK(tie_r.register_route(w.say[0][0].data(), w.say[0][0].size(), {}, &t2) == Status::kOk);
    tie_r.compact();
    std::vector<Router::HeldoutTextQuery> tie_cal;
    const uint32_t g_last = 2;
    for (int q = 0; q < 100; ++q) tie_cal.push_back({w.say[0][1].data(), w.say[0][1].size(), &g_last, 1});
    CHECK(tie_r.calibrate_clauses_heldout(tie_cal.data(), tie_cal.size(), 0.08, 0.01) == Status::kOk);
    bool tie_abs = false;
    const size_t nt = tie_r.route_clauses(w.say[0][1].data(), w.say[0][1].size(), rs, cl_tools, cl_probs, 16, &tie_abs);
    CHECK(!tie_abs && nt == 3);
  }
}

/// Saving, loading, and files that somebody changed on purpose.
static void test_saved_heads() {
  const World w;
  Router::Options opt;
  Router r(w.table(), opt);
  std::vector<uint64_t> ids;
  teach(r, w, 10, &ids);
  uint32_t a, b, tool;
  uint64_t id = 0;
  CHECK(r.register_route("wire cash today", 15, {kSameTypeArgs, -1}, &a) == Status::kOk && r.register_route("send funds again", 16, {0, int32_t(a)}, &b, &id) == Status::kOk && id != 0);
  r.calibrate();
  // Work since the last compaction, a removed tool, a deleted last example: all of it must survive the file.
  for (uint32_t c = 0; c < 8; ++c) for (size_t i = 40; i < 44; ++i) CHECK(r.learn(w.say[c][i].data(), w.say[c][i].size(), c, &id) == Status::kOk);
  for (size_t i = 0; i < 12; ++i) CHECK(r.unlearn(ids[i * 5]) == Status::kOk);
  CHECK(r.remove_route(3) == Status::kOk && r.remove_route(a) == Status::kOk);
  const uint64_t last = id;
  CHECK(r.unlearn(last) == Status::kOk);
  CHECK(r.learn(w.say[1][50].data(), w.say[1][50].size(), 1, nullptr) == Status::kOk);
  std::unique_ptr<RouteScratch> s(new RouteScratch(5));
  const auto file = r.save();
  Router t(w.table(), opt);
  CHECK(t.load(Blob::copy_of(file.data(), file.size())) == Status::kOk);
  CHECK(t.save() == file);
  const auto agree = [&](const Router& x, const Router& y) {
    std::unique_ptr<RouteScratch> sx(new RouteScratch(9)), sy(new RouteScratch(9));
    bool ok = true;
    for (uint32_t c = 0; c < 8; ++c)
      for (size_t i = 60; i < 100; ++i) {
        Decision dx, dy;
        const std::string q = i % 5 ? w.say[c][i] : "don't " + w.say[c][i] + ", " + w.say[(c + 1) % 8][i];
        x.route(q.data(), q.size(), *sx, &dx);
        y.route(q.data(), q.size(), *sy, &dy);
        ok &= same(dx, dy);
      }
    return ok;
  };
  CHECK(agree(r, t));  // bit for bit
  CHECK(t.head().updates_since_compact() == r.head().updates_since_compact());
  uint64_t next = 0, next2 = 0;
  CHECK(t.learn("play music", 10, 2, &next) == Status::kOk && r.learn("play music", 10, 2, &next2) == Status::kOk && next == next2 && next > last);  // a deleted id never comes back
  CHECK(distance(t.head(), r.head()) < 0.01);
  CHECK(t.register_route("x", 0, {0, int32_t(b)}, &tool) == Status::kOk && tool == 10);  // the partner of the removed tool is free again
  {  // all tools removed; no tools at all
    Router e(w.table(), opt), l1(w.table(), opt), l2(w.table(), opt), l3(w.table(), opt);
    const auto none = e.save();
    CHECK(l1.load(Blob::copy_of(none.data(), none.size())) == Status::kOk && l1.head().classes() == 0);
    CHECK(e.register_route("play music", 10, {}, &tool) == Status::kOk && e.remove_route(tool) == Status::kOk);
    const auto empty = e.save();
    CHECK(l2.load(Blob::copy_of(empty.data(), empty.size())) == Status::kOk && l2.head().classes() == 1 && !l2.head().active(0));
    CHECK(l2.register_route("play music", 10, {}, &tool) == Status::kOk && tool == 1);
    CHECK(l3.load(Blob()) == Status::kTruncated);
  }

  // Files with a valid digest and bad content. The router must refuse them and stay usable.
  Router fresh(w.table(), opt);
  const auto refused = [&](const Forged& g) { return fresh.load(g.blob()) == Status::kCorrupt && fresh.head().classes() == 0; };
  const Forged good(file);
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (float x : {nan, inf, -1.f}) {
    CHECK(refused(Forged(good).put(kSecPolicy, offsetof(Policy, energy_min) / 4, x)));
    for (uint32_t q = 0; q < kShotBuckets; ++q) CHECK(refused(Forged(good).put(kSecPolicy, offsetof(Policy, set_quantile) / 4 + q, x)));
    CHECK(refused(Forged(good).put(kSecExampleRadius, 7, x)));
  }
  CHECK(refused(Forged(good).put(kSecPolicy, offsetof(Policy, calibrated) / 4, 2u)) && refused(Forged(good).put(kSecPolicy, offsetof(Policy, weak_energy) / 4, 9u)));
  for (float x : {nan, inf, 1.5f}) CHECK(refused(Forged(good).put(kSecExampleZ, 300, x)));
  for (float x : {nan, inf, 1e30f}) CHECK(refused(Forged(good).put(kSecWeights, 11, x)));
  CHECK(refused(Forged(good).put(kSecExampleClass, 0, 8u)) && refused(Forged(good).put(kSecExampleClass, 0, 77u)));    // a removed tool, no tool
  CHECK(refused(Forged(good).put(kSecExampleId, 0, uint64_t(0))) && refused(Forged(good).put(kSecExampleId, 0, ~uint64_t(0))));
  CHECK(refused(Forged(good).put(kSecState, 0, uint64_t(3))) && refused(Forged(good).put(kSecState, 0, ~uint64_t(0))));  // an id in use would be given out again
  {
    Forged g(good);
    uint64_t second;
    SectionEntry e;
    std::memcpy(&e, &g.v[sizeof(FileHeader) + g.entry(kSecExampleId) * sizeof e], sizeof e);
    std::memcpy(&second, &g.v[size_t(e.offset) + 8], 8);
    CHECK(refused(g.put(kSecExampleId, 0, second)));
  }
  struct R { uint32_t route; int32_t converse; };
  // Out of range, itself, removed (3 and 8), and links that only one side knows.
  for (const R& x : {R{0, -2}, R{0, -999}, R{0, 10}, R{0, 0}, R{0, 3}, R{3, 0}, R{8, 9}, R{0, 1}}) CHECK(refused(Forged(good).put(kSecRoutes, x.route * 4 + 1, x.converse)));
  CHECK(refused(Forged(good).put(kSecRoutes, 2, 2u)));  // active is 0 or 1
  for (uint32_t tag : {kSecExampleZ, kSecExampleId, kSecExampleClass, kSecExampleRadius, kSecWeights, kSecPolicy, kSecState}) CHECK(refused(Forged(good).rename(tag, 0x31313131)));
  CHECK(refused(Forged(good).rename(kSecState, kSecPolicy)));
  // A file cannot switch the audits off or lower the bar for direct runs.
  CHECK(fresh.load(Forged(good).put(kSecPolicy, offsetof(Policy, audit_rate) / 4, 0.f).put(kSecPolicy, offsetof(Policy, direct_above) / 4, 0.f).put(kSecPolicy, offsetof(Policy, min_direct_shots) / 4, 0u).blob()) == Status::kOk);
  CHECK(fresh.policy().audit_rate == 0.05f && fresh.policy().min_direct_shots == 4 && fresh.policy().direct_above == inf);
  // Random damage behind a valid digest: refused or harmless.
  size_t accepted = 0;
  for (int i = 0; i < 300; ++i) {
    Forged g(good);
    for (uint32_t f = 0; f <= rnd(3); ++f) g.v[rnd(2) ? 128 + rnd(32 * 8) : rnd(uint32_t(g.v.size()))] = uint8_t(rnd(256));
    Router x(w.table(), opt);
    if (x.load(g.seal().blob()) != Status::kOk) continue;
    ++accepted;
    Decision d;
    x.route(w.say[1][9].data(), w.say[1][9].size(), *s, &d);
    CHECK(d.n_tools <= kMaxShortlist);
    const Status st = x.learn("book a hotel", 12, 1, nullptr);
    CHECK(st == Status::kOk || st == Status::kCapacity);  // the numbering may be close to its end
  }
  CHECK(accepted > 0 && accepted < 300);

  // More examples than a table may have rows.
  {
    BaseSpec spec;
    spec.dim = 64;
    std::vector<uint8_t> img;
    auto keys = scan("play music");
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    CHECK(build_base(spec, keys, random_rows(keys.size(), 64), std::vector<float>(64, 0.f), &img) == Status::kOk);
    const auto table = Table::make(std::make_shared<Blob>(Blob::copy_of(img.data(), img.size())), Blob(), nullptr);
    Router many(table), again(table);
    CHECK(many.register_route("", 0, {}, &tool) == Status::kOk);
    for (uint32_t i = 0; i <= kMaxRows; ++i) if (many.append("play music", 10, 0, nullptr) != Status::kOk) CHECK(false);
    const auto big = many.save();
    CHECK(again.load(Blob::copy_of(big.data(), big.size())) == Status::kOk && again.head().examples() == kMaxRows + 1);
  }
}

/// The scope gate and the shortlist sets on catalogues where the Round-4 rules failed.
static void test_calibration() {
  const World w;
  Router::Options opt;
  std::unique_ptr<RouteScratch> s(new RouteScratch(5));
  // The table knows these texts, but no tool stands for them: tools 0..k-1 are registered, the texts belong to the others.
  size_t valid = 0, valid_rejected = 0, foreign = 0, foreign_rejected = 0;  // with 14 examples, both catalogues together
  for (uint32_t k : {2u, 4u})
    for (size_t shots : {1u, 2u, 14u}) {
      Router r(w.table(), opt);
      uint32_t tool;
      for (uint32_t c = 0; c < k; ++c) CHECK(r.register_route(w.say[c][0].data(), w.say[c][0].size(), {}, &tool) == Status::kOk);
      for (uint32_t c = 0; c < k; ++c) for (size_t i = 1; i < shots; ++i) CHECK(r.append(w.say[c][i].data(), w.say[c][i].size(), c, nullptr) == Status::kOk);
      r.compact();
      r.calibrate();
      // Above the energy of flat logits for a typical text: a gate below it can never reject one.
      std::vector<float> radius;
      r.head().for_each_example([&](uint64_t, uint32_t, const float*, float x) { radius.push_back(x); });
      const float rq = k <= 8 ? 0.50f : std::min(0.50f, 0.16f + 0.045f * float(shots));
      const size_t r_idx = std::min(radius.size() - 1, size_t(rq * float(radius.size())));
      std::nth_element(radius.begin(), radius.begin() + long(r_idx), radius.end());
      CHECK(r.policy().calibrated && r.policy().energy_min >= 0.999f * radius[r_idx] * kTemperature * std::log(float(k)));
      CHECK(r.policy().weak_energy == (shots < 2));
      size_t in = 0, out = 0, n_in = 0, n_out = 0;
      Decision d;
      for (uint32_t c = 0; c < 8; ++c)
        for (size_t i = 60; i < 100; ++i) {
          r.route(w.say[c][i].data(), w.say[c][i].size(), *s, &d);
          (c < k ? n_in : n_out) += 1;
          (c < k ? in : out) += (d.flags & kFlagOutOfScope) != 0;
          CHECK(((d.flags & kFlagWeakScope) != 0) == (shots < 2));
        }
      if (r.policy().weak_energy)
        CHECK(in == 0 && out == 0);  // weak_energy skips scope abstention while raising kFlagWeakScope
      else
        CHECK(out * n_in > in * n_out);  // with >= 2 examples per tool the scope gate points the right way
      if (shots == 14) { valid += n_in; valid_rejected += in; foreign += n_out; foreign_rejected += out; }
    }
  CHECK(valid_rejected * 100 <= valid * 20 && foreign_rejected * 100 >= foreign * 70);
  // Tools with many examples: scored one at a time they look surer than they were with 12. The wider estimate wins, and one
  // that has too few scores does not count: at 14 examples per tool only 8 * 2 can be taken away.
  float wider = 1.f;  // how much of the room below 1 the wider estimate leaves, at best; single catalogues vary a lot
  for (uint32_t shots : {14u, 28u, 28u, 28u}) {
    const uint32_t k = 8, dim = 64;
    const Points pts(k, dim);
    LiveHead h(dim);
    uint32_t c;
    struct Ex { uint64_t id; uint32_t c; std::vector<float> z; };
    std::vector<Ex> all;
    for (uint32_t i = 0; i < k; ++i) h.add_class(&c);
    for (uint32_t i = 0; i < k * shots; ++i) { all.push_back({0, i % k, pts.draw(i % k, 3.f)}); CHECK(h.append(all.back().z.data(), 1.f, i % k, &all.back().id) == Status::kOk); }
    h.compact();
    Policy p;
    calibrate(h, CalibrationOptions(), &p);
    std::vector<float> l(k), prob(k), own;
    HeadSnapshot snap;
    for (const Ex& e : all) {
      CHECK(h.unlearn(e.id) == Status::kOk);
      h.snapshot(snap);
      snap.logits(e.z.data(), l.data());
      score(l.data(), k, 1.f, prob.data());
      own.push_back(1.f - prob[e.c]);
      CHECK(h.learn_as(e.z.data(), 1.f, e.c, e.id, nullptr) == Status::kOk);
    }
    const float one_at_a_time = conformal_quantile(own, 0.05), q = p.set_quantile[kShotBuckets - 1];
    CHECK(q < 1.f && q >= one_at_a_time - 0.02f);
    if (shots == 28) wider = std::min(wider, (1.f - q) / (1.f - one_at_a_time));
  }
  CHECK(wider < 0.7f);
}

/// Readers route while the writer learns, unlearns and compacts. Run under -fsanitize=thread.
static void test_threads() {
#if defined(__wasm__)
  return;  // built without threads there
#endif
  const World w;
  Router r(w.table(true));
  std::vector<uint64_t> ids;
  teach(r, w, 10, &ids);
  std::atomic<bool> stop{false};
  std::atomic<size_t> routed{0}, wrong{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 3; ++t)
    readers.emplace_back([&, t] {
      std::unique_ptr<RouteScratch> s(new RouteScratch(uint64_t(t)));
      Decision d;
      uint64_t last = 0;
      for (size_t i = 0; !stop.load() || i < 200; ++i) {
        const uint32_t c = uint32_t(i % 8);
        const std::string& q = w.say[c][20 + i % 60];
        r.route(q.data(), q.size(), *s, &d);
        wrong += d.epoch < last || d.n_tools == 0 || d.tools[0] >= 8 || !(d.p1 > 0.f && d.p1 <= 1.f);
        last = d.epoch;
        ++routed;
      }
    });
  LiveHead background = r.copy_head();
  std::thread worker([&] { background.compact(1e-4f, 100); });
  for (int i = 0; i < 120; ++i) {
    const std::string& q = w.say[size_t(i % 8)][size_t(90 + i % 30)];
    uint64_t id = 0;
    CHECK(r.learn(q.data(), q.size(), uint32_t(i % 8), &id) == Status::kOk);
    if (i % 3 == 0) CHECK(r.unlearn(id) == Status::kOk);
  }
  worker.join();
  r.adopt_head(std::move(background));
  CHECK(r.head().examples() == 80 + 80);
  stop = true;
  for (auto& t : readers) t.join();
  CHECK(wrong == 0 && routed >= 600);
}

static void test_c_api() {
  const World w;
  const std::string dir = std::getenv("TMPDIR") ? std::getenv("TMPDIR") : ".";
  const std::string sfx = "_" + std::to_string(unsigned(reinterpret_cast<uintptr_t>(&w) ^ clock()));
  const std::string bp = dir + "/spn_test" + sfx + ".spnx", dp = dir + "/spn_test" + sfx + ".spnd", hp = dir + "/spn_test" + sfx + ".spnh";
  const auto put = [](const std::string& p, const std::vector<uint8_t>& v) { std::FILE* f = std::fopen(p.c_str(), "wb"); CHECK(f && std::fwrite(v.data(), 1, v.size(), f) == v.size()); if (f) std::fclose(f); };
  put(bp, w.base);
  put(dp, w.delta);
  spn_base* b = nullptr;
  spn_router *r = nullptr, *q = nullptr;
  CHECK(spn_base_open((dir + "/missing").c_str(), &b) == SPN_STATUS_NOT_FOUND);
  CHECK(spn_base_open(dp.c_str(), &b) == int(Status::kUnsupported));
  CHECK(spn_base_open(bp.c_str(), &b) == 0);
  CHECK(spn_router_open(b, bp.c_str(), 0.02, 0.05f, &r) == int(Status::kUnsupported));
  CHECK(spn_router_open(b, dp.c_str(), 2.0, 0.05f, &r) == int(Status::kInvalidArgument));
  CHECK(spn_router_open(b, dp.c_str(), 0.02, 0.05f, &r) == 0 && spn_router_open(b, dp.c_str(), 0.02, 0.05f, &q) == 0);
  spn_base_close(b);  // the routers keep the mapping alive
  uint32_t tool;
  uint64_t id = 0, first[8];
  for (uint32_t c = 0; c < 8; ++c) {
    CHECK(spn_register_route(r, w.say[c][0].data(), w.say[c][0].size(), 0, -1, &tool, &first[c]) == 0 && tool == c && first[c] > 0);
    for (size_t i = 1; i < 6; ++i) CHECK(spn_learn(r, w.say[c][i].data(), w.say[c][i].size(), c, &id) == 0);
  }
  double cert = -1;
  CHECK(spn_unlearn(r, id) == 0 && spn_unlearn(r, id) == int(Status::kNotFound) && spn_compact(r, 1e-3f, &cert) == 0 && cert >= 0 && spn_calibrate(r) == 0);
  CHECK(spn_router_save(r, hp.c_str()) == 0 && spn_router_load(q, hp.c_str()) == 0);
  spn_decision d, e;
  uint32_t sample = 99;  // a tool whose text is in scope
  for (uint32_t c = 0; c < 8; ++c) {  // the loaded router answers like the saved one, single and batch
    const std::string& t = w.say[c][2];
    const uint32_t off[] = {0, uint32_t(t.size())};
    CHECK(spn_route(r, t.data(), t.size(), &d) == 0 && d.calibration == 1 && spn_route_batch(q, t.data(), off, 1, &e) == 0);
    CHECK(d.n_tools == e.n_tools && d.tools[0] == e.tools[0] && d.energy == e.energy && d.p1 == e.p1);
    if (d.n_tools) sample = c;
  }
  CHECK(spn_record_outcome(r, &d, 1) == 0 && sample < 8);
  CHECK(std::string(spn_status_name(SPN_OK)) == "ok" && std::string(spn_status_name(SPN_STATUS_NOT_FOUND)) == "not found" && std::string(spn_status_name(99)) == "?");
  // Null pointers, decreasing offsets and bad numbers are answered, not followed.
  const int bad = SPN_STATUS_INVALID_ARGUMENT;
  spn_base* nb = nullptr;
  spn_router* nr = nullptr;
  const uint32_t up[] = {0, 2}, down[] = {2, 0};
  CHECK(spn_base_open(nullptr, &nb) == bad && spn_base_open(bp.c_str(), nullptr) == bad);
  CHECK(spn_base_open(bp.c_str(), &nb) == 0 && spn_router_open(nullptr, nullptr, 0.02, 0.05f, &nr) == bad && spn_router_open(nb, nullptr, 0.02, 0.05f, nullptr) == bad);
  for (float x : {-0.1f, 1.1f, std::nanf("")}) CHECK(spn_router_open(nb, nullptr, 0.02, x, &nr) == bad && spn_router_open(nb, nullptr, double(x), 0.05f, &nr) == bad);
  CHECK(spn_router_open(nb, (dir + "/missing").c_str(), 0.02, 0.05f, &nr) == SPN_STATUS_NOT_FOUND && nr == nullptr);
  CHECK(spn_router_open(nb, nullptr, 0.02, 0.05f, &nr) == 0);
  spn_base_close(nb);
  CHECK(spn_router_load(nr, (dir + "/missing").c_str()) == SPN_STATUS_NOT_FOUND && spn_router_load(nr, nullptr) == bad && spn_router_load(nullptr, hp.c_str()) == bad);
  CHECK(spn_router_load(nr, hp.c_str()) == SPN_STATUS_DIGEST_MISMATCH && spn_router_load(nr, bp.c_str()) == SPN_STATUS_UNSUPPORTED);  // saved with a delta
  CHECK(spn_router_save(nullptr, hp.c_str()) == bad && spn_router_save(nr, nullptr) == bad && spn_router_save(nr, "/nonexistent/x") == SPN_STATUS_NOT_FOUND);
  CHECK(spn_register_route(nullptr, "x", 1, 0, -1, &tool, &id) == bad && spn_register_route(nr, nullptr, 1, 0, -1, &tool, &id) == bad && spn_register_route(nr, "play music", 10, 0, -5, &tool, &id) == bad);
  CHECK(spn_register_route(nr, nullptr, 0, 0, -1, nullptr, nullptr) == 0 && spn_register_route(nr, "play music", 10, 0, 0, &tool, &id) == 0 && tool == 1);
  CHECK(spn_learn(nullptr, "x", 1, 0, &id) == bad && spn_learn(nr, nullptr, 1, 0, &id) == bad && spn_learn(nr, "play music", 10, 9, &id) == SPN_STATUS_NOT_FOUND && spn_learn(nr, "play music", 10, 1, nullptr) == 0);
  CHECK(spn_unlearn(nullptr, 1) == bad && spn_calibrate(nullptr) == bad && spn_compact(nullptr, 1e-3f, nullptr) == bad && spn_compact(nr, 0.f, nullptr) == bad && spn_compact(nr, std::nanf(""), nullptr) == bad && spn_compact(nr, 1e-3f, nullptr) == 0);
  CHECK(spn_route(nullptr, "hi", 2, &d) == bad && spn_route(nr, nullptr, 2, &d) == bad && spn_route(nr, "hi", 2, nullptr) == bad && spn_route(nr, nullptr, 0, &d) == 0 && d.action == SPN_ABSTAIN);
  std::memset(&d, 0x5A, sizeof d);
  e = d;
  CHECK(spn_route_batch(nullptr, "hi", up, 1, &d) == bad && spn_route_batch(nr, nullptr, up, 1, &d) == bad && spn_route_batch(nr, "hi", nullptr, 1, &d) == bad && spn_route_batch(nr, "hi", up, 1, nullptr) == bad && spn_route_batch(nr, "hi", down, 1, &d) == bad);
  CHECK(std::memcmp(&d, &e, sizeof d) == 0 && spn_route_batch(nr, nullptr, nullptr, 0, nullptr) == 0);
  CHECK(spn_route(nr, "play music", 10, &d) == 0 && (d.flags & SPN_FLAG_WARMUP) && spn_record_outcome(nr, nullptr, 1) == bad && spn_record_outcome(nullptr, &d, 1) == bad);
  for (float x : {std::nanf(""), -1.f, 2.f}) { e = d; e.confidence = x; CHECK(e.calibration == 1 && spn_record_outcome(nr, &e, 0) == bad); }
  CHECK(spn_remove_route(nr, 1) == 0 && spn_remove_route(nr, 1) == SPN_STATUS_NOT_FOUND && spn_remove_route(nullptr, 0) == bad);
  spn_router_close(nr);
  spn_router_close(nullptr);
  spn_base_close(nullptr);
  const char* defs[8] = {"0", "1", "2", "3", "4", "5", "6", "7"};
  char json[64];
  CHECK(spn_route(r, w.say[sample][2].data(), w.say[sample][2].size(), &d) == 0 && d.n_tools > 0);
  const size_t need = spn_write_tools_json(&d, defs, 8, json, sizeof json);
  CHECK(need == 2u * d.n_tools + 1 && json[0] == '[' && json[1] == char('0' + d.tools[0]) && json[need - 1] == ']' && json[need] == 0);
  CHECK(spn_write_tools_json(&d, defs, 8, nullptr, 0) == need && spn_write_tools_json(nullptr, defs, 8, json, 64) == 0 && spn_write_tools_json(&d, nullptr, 8, json, 64) == 0 && spn_write_tools_json(&d, defs, d.tools[0], json, 64) == 0);
  d.n_tools = 1000;
  CHECK(spn_write_tools_json(&d, defs, 8, json, sizeof json) == 0);
  // The description is an example like any other: replace it through its id.
  CHECK(spn_unlearn(r, first[2]) == 0 && spn_unlearn(r, first[2]) == SPN_STATUS_NOT_FOUND);
  spn_router_close(r);
  spn_router_close(q);
  for (const auto& p : {bp, dp, hp}) std::remove(p.c_str());
}

static int run(const char* seed) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (seed) { g_rng.seed(std::strtoull(seed, nullptr, 10)); g_default_seed = false; }
  const std::pair<const char*, void (*)()> tests[] = {{"scanner", test_scanner}, {"kernels", test_kernels}, {"tables", test_tables}, {"headers", test_blobs_and_headers}, {"damaged files", test_damaged_files},
                                                      {"live head", test_live_head}, {"gate", test_gate}, {"router", test_router}, {"saved heads", test_saved_heads}, {"calibration", test_calibration}, {"threads", test_threads}, {"C interface", test_c_api}};
  for (const auto& t : tests) {
    const auto t0 = std::clock();
    const int checks = g_checks, failed = g_failed;
    t.second();
    std::printf("%-14s %7d checks, %d failed, %.1f s\n", t.first, g_checks - checks, g_failed - failed, double(std::clock() - t0) / CLOCKS_PER_SEC);
  }
  std::printf("%s: %d checks, %d failed\n", g_failed ? "FAILED" : "PASSED", g_checks, g_failed);
  return g_failed != 0;
}

#if defined(__EMSCRIPTEN__)  // the packaged 3.1.6 never calls a main() with arguments, and still exits with 0
int main() { return run(nullptr); }
#else
int main(int argc, char** argv) { return run(argc > 1 ? argv[1] : nullptr); }  // optional: seed of all generated data (default 7)
#endif
