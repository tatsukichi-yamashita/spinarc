// Spinarc v1.0 binary format: on-disk structures, validation, and image writers.
//
// Every artifact is one little-endian file that is used in place (mmap or a 64-byte aligned buffer).
// Nothing in a mapped file is trusted until `parse_*` has checked every offset, bucket, row id and remap entry.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace spinarc {

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "Spinarc v1.0 artifacts are little-endian and are used in place"
#endif

constexpr uint32_t kFormatMajor = 1, kFormatMinor = 0;
constexpr uint32_t kMaxDim = 256;
constexpr uint32_t kSlots = 10;             // entries per bucket
constexpr uint32_t kMaxRows = 1u << 17;     // base rows + tenant rows (17-bit row id)
constexpr uint32_t kMaxBuckets = 1u << 15;  // remap entries keep 15 bits for the bucket index
constexpr uint32_t kMaxExamples = 1u << 24; // examples in one head; LiveHead refuses more, so every saved head can be loaded
constexpr uint16_t kRemapTenant = 0x8000;   // remap entry: tenant bucket (else base bucket)
constexpr size_t kAlign = 64;

enum class Status : int {
  kOk = 0,
  kBadMagic,
  kBadVersion,
  kTruncated,
  kMisaligned,
  kCorrupt,          // a bucket, row id, remap entry or section is out of range
  kDigestMismatch,   // the artifact was built for a different base or overlay
  kUnsupported,
  kIndexFull,        // cuckoo placement failed; nothing was changed
  kTagAlias,         // a new key cannot be told apart from an existing one; nothing was changed
  kCapacity,
  kNotFound,
  kDuplicate,
  kInvalidArgument,
};

inline const char* status_name(Status s) noexcept {
  switch (s) {
    case Status::kOk: return "ok";
    case Status::kBadMagic: return "bad magic";
    case Status::kBadVersion: return "bad version";
    case Status::kTruncated: return "truncated";
    case Status::kMisaligned: return "misaligned";
    case Status::kCorrupt: return "corrupt";
    case Status::kDigestMismatch: return "digest mismatch";
    case Status::kUnsupported: return "unsupported";
    case Status::kIndexFull: return "index full";
    case Status::kTagAlias: return "tag alias";
    case Status::kCapacity: return "capacity";
    case Status::kNotFound: return "not found";
    case Status::kDuplicate: return "duplicate";
    case Status::kInvalidArgument: return "invalid argument";
  }
  return "?";
}

constexpr uint32_t fourcc(char a, char b, char c, char d) noexcept {
  return uint32_t(uint8_t(a)) | uint32_t(uint8_t(b)) << 8 | uint32_t(uint8_t(c)) << 16 | uint32_t(uint8_t(d)) << 24;
}

enum : uint32_t {
  kKindBase = 1,
  kKindDelta = 2,
  kKindHead = 3,
  // base sections
  kSecIndex = fourcc('I', 'N', 'D', 'X'),   // Bucket10[n_buckets]
  kSecRows = fourcc('R', 'O', 'W', 'S'),    // uint8_t[n_rows * dim / 2]
  kSecMean = fourcc('M', 'E', 'A', 'N'),    // float[dim]
  kSecKeys = fourcc('K', 'E', 'Y', 'S'),    // uint64_t[n_rows], row order; read only when a tenant delta is compiled
  // delta sections
  kSecRemap = fourcc('R', 'E', 'M', 'P'),   // uint16_t[n_buckets of the base]
  kSecDirty = fourcc('D', 'I', 'D', 'X'),   // Bucket10[...]: replacement buckets
  kSecDeltaRows = fourcc('D', 'R', 'O', 'W'),  // a delta may also carry its own MEAN
  // head sections (n = examples = header.n_rows, k = classes)
  kSecExampleZ = fourcc('E', 'X', 'V', 'C'),       // float[n * dim]
  kSecExampleId = fourcc('E', 'X', 'I', 'D'),      // uint64_t[n]
  kSecExampleClass = fourcc('E', 'X', 'C', 'L'),   // uint32_t[n]
  kSecExampleRadius = fourcc('E', 'X', 'R', 'A'),  // float[n]
  kSecWeights = fourcc('C', 'L', 'W', 'T'),        // float[k * (dim + 1)]
  kSecRoutes = fourcc('R', 'O', 'U', 'T'),         // StoredRoute[k]
  kSecPolicy = fourcc('P', 'O', 'L', 'Y'),         // Policy[1]
  kSecState = fourcc('S', 'T', 'A', 'T'),          // StoredState[1]: last example id given out, updates since compaction
};

/// 128-byte file header.
struct FileHeader {
  char magic[8];            // "SPINARC1"
  uint32_t major, minor;
  uint32_t kind;            // kKindBase, kKindDelta or kKindHead
  uint32_t n_sections;
  uint64_t file_bytes;
  uint64_t content_digest;  // digest64 of every byte after the header
  uint64_t base_digest;     // delta: digest of its base; head: digest of the table its vectors came from; base: 0
  uint64_t hash_seed;
  uint32_t dim, n_rows, n_buckets, scanner_id;  // head: n_rows counts examples; n_buckets, unit and seed are those of its table
  float unit;               // value of one quantisation step: x = unit * weight * q
  uint32_t reserved[13];
};
static_assert(sizeof(FileHeader) == 128, "FileHeader layout");

struct SectionEntry {
  uint32_t tag, elem_bytes;
  uint64_t offset, bytes;
  uint64_t reserved;
};
static_assert(sizeof(SectionEntry) == 32, "SectionEntry layout");

/// One cache line: 10 entries. An entry is a 22-bit tag, a "second choice" flag, a 17-bit row id and a 7-bit weight.
struct alignas(64) Bucket10 {
  uint16_t tag_lo[kSlots];  // 16 tag bits, never 0 for a used slot (0 = empty)
  uint16_t row_lo[kSlots];
  uint8_t tag_hi[kSlots];   // bits 1..7: 7 more tag bits; bit 0: the entry sits in its second-choice bucket
  uint8_t w_row[kSlots];    // bits 0..6: weight 1..127; bit 7: row id bit 16
  uint32_t spill;           // 32-bit filter of the keys whose first choice is here but which live in their second choice
};
static_assert(sizeof(Bucket10) == 64 && std::is_trivially_copyable<Bucket10>::value, "Bucket10 layout");

struct StoredRoute { uint32_t flags; int32_t converse_of; uint32_t active, reserved; };
struct StoredState { uint64_t last_id; uint32_t updates, reserved; };
static_assert(sizeof(StoredRoute) == 16 && sizeof(StoredState) == 16, "head section layout");

// ---- hashing -------------------------------------------------------------------------------------------------------

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 29);
}
inline uint64_t finish(uint64_t h) noexcept {
  h ^= h >> 32;
  h *= 0xD6E8FEB86659FD93ull;
  h ^= h >> 32;
  return h ? h : 1;
}
inline uint64_t reseed(uint64_t key, uint64_t seed) noexcept { return seed ? finish(key ^ seed) : key; }

// Position of a key: two buckets, a 22-bit tag and one spill-filter bit, all from disjoint or remixed hash bits.
inline uint32_t bucket1(uint64_t h, uint32_t mask) noexcept { return uint32_t(h >> 32) & mask; }
inline uint32_t bucket2(uint64_t h, uint32_t mask) noexcept {
  // An odd distance from b1, so b2 != b1 for every table with at least two buckets.
  const uint64_t x = (h ^ (h >> 19)) * 0xBF58476D1CE4E5B9ull;
  return (bucket1(h, mask) + (uint32_t(x >> 32) | 1u)) & mask;
}
inline uint16_t tag_low(uint64_t h) noexcept { return uint16_t(uint16_t(h) | 1u); }
inline uint8_t tag_high(uint64_t h) noexcept { return uint8_t(((h >> 16) & 0x7Fu) << 1); }
inline uint32_t spill_bit(uint64_t h) noexcept { return 1u << ((h >> 23) & 31u); }

/// Not cryptographic: detects the wrong file, truncation and bit rot, not tampering.
inline uint64_t digest64(const void* data, size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t a = 0x5350494E41524331ull ^ n, b = 0x9E3779B97F4A7C15ull;
  while (n >= 16) {
    uint64_t v[2];
    std::memcpy(v, p, 16);
    a = mix(a, v[0]);
    b = mix(b, v[1]);
    p += 16;
    n -= 16;
  }
  uint64_t v[2] = {0, 0};
  std::memcpy(v, p, n);
  return finish(mix(mix(a, v[0]), mix(b, v[1])));
}

// ---- entry access --------------------------------------------------------------------------------------------------

inline uint32_t entry_row(const Bucket10& b, uint32_t s) noexcept { return uint32_t(b.row_lo[s]) | uint32_t(b.w_row[s] >> 7) << 16; }
inline uint32_t entry_weight(const Bucket10& b, uint32_t s) noexcept { return b.w_row[s] & 0x7Fu; }
inline void set_entry(Bucket10& b, uint32_t s, uint64_t h, uint32_t row, uint32_t weight, bool second) noexcept {
  b.tag_lo[s] = tag_low(h);
  b.tag_hi[s] = uint8_t(tag_high(h) | (second ? 1u : 0u));
  b.row_lo[s] = uint16_t(row);
  b.w_row[s] = uint8_t((weight & 0x7Fu) | ((row >> 16) & 1u) << 7);
}

// ---- parsed views --------------------------------------------------------------------------------------------------

/// A validated base table. Pointers refer to the caller's buffer.
struct BaseTable {
  const FileHeader* header = nullptr;
  const Bucket10* index = nullptr;
  const uint8_t* rows = nullptr;
  const float* mean = nullptr;
  const uint64_t* keys = nullptr;  // may be null (stripped base: no tenant delta can be compiled from it)
  uint32_t mask = 0;
  uint64_t digest() const noexcept { return header->content_digest; }
};

/// A validated tenant delta.
struct DeltaTable {
  const FileHeader* header = nullptr;
  const uint16_t* remap = nullptr;
  const Bucket10* dirty = nullptr;
  const uint8_t* rows = nullptr;
  const float* mean = nullptr;  // null: use the mean of the base
  uint32_t n_dirty = 0;
};

namespace detail {

inline bool row_stride_ok(uint32_t dim) noexcept { return dim >= 64 && dim <= kMaxDim && dim % 64 == 0; }

inline Status parse_header(const void* data, size_t n, uint32_t kind, const FileHeader** out) noexcept {
  if (data == nullptr || n < sizeof(FileHeader)) return Status::kTruncated;
  if (reinterpret_cast<uintptr_t>(data) % kAlign != 0) return Status::kMisaligned;
  const auto* h = static_cast<const FileHeader*>(data);
  if (std::memcmp(h->magic, "SPINARC1", 8) != 0) return Status::kBadMagic;
  if (h->major != kFormatMajor) return Status::kBadVersion;
  if (h->kind != kind) return Status::kUnsupported;
  if (h->file_bytes > n) return Status::kTruncated;
  if (h->file_bytes < sizeof(FileHeader) || h->n_sections > 64) return Status::kCorrupt;
  if (sizeof(FileHeader) + uint64_t(h->n_sections) * sizeof(SectionEntry) > h->file_bytes) return Status::kTruncated;
  if (!row_stride_ok(h->dim)) return Status::kUnsupported;
  if (!(h->unit > 0.f && h->unit < 1e6f)) return Status::kCorrupt;
  if (h->n_buckets < 2 || h->n_buckets > kMaxBuckets || (h->n_buckets & (h->n_buckets - 1)) != 0) return Status::kCorrupt;
  if (h->n_rows > (kind == kKindHead ? kMaxExamples : kMaxRows)) return Status::kCorrupt;
  // A tag names one section. With two, a reader and a checker could look at different bytes.
  const auto* sec = reinterpret_cast<const SectionEntry*>(static_cast<const uint8_t*>(data) + sizeof(FileHeader));
  for (uint32_t i = 0; i < h->n_sections; ++i)
    for (uint32_t j = 0; j < i; ++j)
      if (sec[i].tag == sec[j].tag) return Status::kCorrupt;
  *out = h;
  return Status::kOk;
}

/// Finds a section and checks that it is inside the file, aligned, and holds exactly `count` elements of `elem` bytes.
inline Status find_section(const FileHeader* h, uint32_t tag, uint64_t elem, uint64_t count, const void** out) noexcept {
  const auto* base = reinterpret_cast<const uint8_t*>(h);
  const auto* sec = reinterpret_cast<const SectionEntry*>(base + sizeof(FileHeader));
  for (uint32_t i = 0; i < h->n_sections; ++i) {
    if (sec[i].tag != tag) continue;
    if (sec[i].offset % kAlign != 0) return Status::kMisaligned;
    if (sec[i].offset > h->file_bytes || sec[i].bytes > h->file_bytes - sec[i].offset) return Status::kTruncated;
    if (sec[i].elem_bytes != elem || sec[i].bytes != elem * count) return Status::kCorrupt;
    *out = base + sec[i].offset;
    return Status::kOk;
  }
  return Status::kNotFound;
}

/// The same for a section that the file cannot do without. kNotFound is left for files that do not exist.
inline Status need_section(const FileHeader* h, uint32_t tag, uint64_t elem, uint64_t count, const void** out) noexcept {
  const Status st = find_section(h, tag, elem, count, out);
  return st == Status::kNotFound ? Status::kCorrupt : st;
}

inline uint64_t section_bytes(const FileHeader* h, uint32_t tag) noexcept {
  const auto* sec = reinterpret_cast<const SectionEntry*>(reinterpret_cast<const uint8_t*>(h) + sizeof(FileHeader));
  for (uint32_t i = 0; i < h->n_sections; ++i)
    if (sec[i].tag == tag) return sec[i].bytes;
  return 0;
}

/// Every used slot must point at an existing row and carry a non-zero weight.
inline bool buckets_ok(const Bucket10* b, size_t n, uint32_t row_limit) noexcept {
  uint32_t bad = 0;
  for (size_t i = 0; i < n; ++i)
    for (uint32_t s = 0; s < kSlots; ++s) {
      const uint32_t used = b[i].tag_lo[s] != 0;
      bad |= used & uint32_t(entry_row(b[i], s) >= row_limit || entry_weight(b[i], s) == 0);
    }
  return bad == 0;
}

/// Lays out header + sections + 64-byte aligned payloads.
class ImageWriter {
 public:
  void add(uint32_t tag, uint32_t elem_bytes, const void* data, size_t bytes) { parts_.push_back({tag, elem_bytes, data, bytes}); }
  std::vector<uint8_t> finish(FileHeader h) const {
    std::vector<SectionEntry> table;
    uint64_t off = align(sizeof(FileHeader) + parts_.size() * sizeof(SectionEntry));
    for (const Part& p : parts_) {
      table.push_back({p.tag, p.elem, off, p.bytes, 0});
      off = align(off + p.bytes);
    }
    std::memcpy(h.magic, "SPINARC1", 8);
    h.major = kFormatMajor;
    h.minor = kFormatMinor;
    h.n_sections = uint32_t(parts_.size());
    h.file_bytes = off;
    std::vector<uint8_t> img(off, 0);
    if (!table.empty()) std::memcpy(img.data() + sizeof(FileHeader), table.data(), table.size() * sizeof(SectionEntry));
    for (size_t i = 0; i < parts_.size(); ++i)
      if (parts_[i].bytes) std::memcpy(img.data() + table[i].offset, parts_[i].data, parts_[i].bytes);
    h.content_digest = digest64(img.data() + sizeof(FileHeader), img.size() - sizeof(FileHeader));
    std::memcpy(img.data(), &h, sizeof h);
    return img;
  }

 private:
  struct Part { uint32_t tag, elem; const void* data; size_t bytes; };
  static uint64_t align(uint64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }
  std::vector<Part> parts_;
};

}  // namespace detail

/// Recomputes the content digest (about 1 ms for an 8 MB base). `parse_*` does not do this: it only proves memory safety.
inline bool verify_digest(const FileHeader* h) noexcept {
  return digest64(reinterpret_cast<const uint8_t*>(h) + sizeof(FileHeader), size_t(h->file_bytes) - sizeof(FileHeader)) == h->content_digest;
}

namespace detail {
/// Every |x[i]| <= limit. False for NaN and infinity (compared as bits, so that -ffast-math cannot remove the test).
inline bool all_within(const float* x, size_t n, float limit) noexcept {
  uint32_t top, bad = 0;
  std::memcpy(&top, &limit, 4);
  for (size_t i = 0; i < n; ++i) {
    uint32_t u;
    std::memcpy(&u, x + i, 4);
    bad |= uint32_t((u & 0x7FFFFFFFu) > top);
  }
  return bad == 0;
}
constexpr float kMaxMean = 1e12f;  // far above any real output mean; keeps the squared length of an encoded text finite
}  // namespace detail

inline Status parse_base(const void* data, size_t n, BaseTable* out) noexcept {
  const FileHeader* h = nullptr;
  Status st = detail::parse_header(data, n, kKindBase, &h);
  if (st != Status::kOk) return st;
  if (h->base_digest != 0) return Status::kCorrupt;
  BaseTable t;
  t.header = h;
  const void *ix = nullptr, *rows = nullptr, *mean = nullptr, *keys = nullptr;
  if ((st = detail::need_section(h, kSecIndex, sizeof(Bucket10), h->n_buckets, &ix)) != Status::kOk) return st;
  if ((st = detail::need_section(h, kSecRows, h->dim / 2, h->n_rows, &rows)) != Status::kOk) return st;
  if ((st = detail::need_section(h, kSecMean, sizeof(float), h->dim, &mean)) != Status::kOk) return st;
  st = detail::find_section(h, kSecKeys, sizeof(uint64_t), h->n_rows, &keys);
  if (st != Status::kOk && st != Status::kNotFound) return st;
  t.index = static_cast<const Bucket10*>(ix);
  t.rows = static_cast<const uint8_t*>(rows);
  t.mean = static_cast<const float*>(mean);
  t.keys = static_cast<const uint64_t*>(keys);
  t.mask = h->n_buckets - 1;
  if (!detail::buckets_ok(t.index, h->n_buckets, h->n_rows) || !detail::all_within(t.mean, h->dim, detail::kMaxMean)) return Status::kCorrupt;
  *out = t;
  return Status::kOk;
}

inline Status parse_delta(const void* data, size_t n, const BaseTable& base, DeltaTable* out) noexcept {
  const FileHeader* h = nullptr;
  Status st = detail::parse_header(data, n, kKindDelta, &h);
  if (st != Status::kOk) return st;
  const FileHeader* bh = base.header;
  if (h->base_digest != bh->content_digest) return Status::kDigestMismatch;
  if (h->dim != bh->dim || h->n_buckets != bh->n_buckets || h->hash_seed != bh->hash_seed || h->unit != bh->unit ||
      h->scanner_id != bh->scanner_id || h->n_rows > kMaxRows - bh->n_rows)
    return Status::kCorrupt;
  DeltaTable t;
  t.header = h;
  const uint64_t dirty_bytes = detail::section_bytes(h, kSecDirty);
  if (dirty_bytes % sizeof(Bucket10) != 0 || dirty_bytes / sizeof(Bucket10) > h->n_buckets) return Status::kCorrupt;
  t.n_dirty = uint32_t(dirty_bytes / sizeof(Bucket10));
  const void *rm = nullptr, *dx = nullptr, *rows = nullptr;
  if ((st = detail::need_section(h, kSecRemap, sizeof(uint16_t), h->n_buckets, &rm)) != Status::kOk) return st;
  if ((st = detail::need_section(h, kSecDirty, sizeof(Bucket10), t.n_dirty, &dx)) != Status::kOk) return st;
  if ((st = detail::need_section(h, kSecDeltaRows, h->dim / 2, h->n_rows, &rows)) != Status::kOk) return st;
  const void* mean = nullptr;
  st = detail::find_section(h, kSecMean, sizeof(float), h->dim, &mean);
  if (st != Status::kOk && st != Status::kNotFound) return st;
  t.mean = static_cast<const float*>(mean);
  if (t.mean && !detail::all_within(t.mean, h->dim, detail::kMaxMean)) return Status::kCorrupt;
  t.remap = static_cast<const uint16_t*>(rm);
  t.dirty = static_cast<const Bucket10*>(dx);
  t.rows = static_cast<const uint8_t*>(rows);
  uint32_t bad = 0;
  for (uint32_t b = 0; b < h->n_buckets; ++b) {
    const uint32_t v = t.remap[b], i = v & 0x7FFFu;
    bad |= (v & kRemapTenant) ? uint32_t(i >= t.n_dirty) : uint32_t(i != b);
  }
  if (bad || !detail::buckets_ok(t.dirty, t.n_dirty, bh->n_rows + h->n_rows)) return Status::kCorrupt;
  *out = t;
  return Status::kOk;
}

}  // namespace spinarc
