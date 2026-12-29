#include "songyan_grammar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

constexpr uint32_t kSygrMagic = 0x52475953u;  // "SYGR" little-endian
constexpr uint32_t kSygrVersion = 1u;
constexpr uint32_t kMaxOrder = 4u;
constexpr uint32_t kBucketBits = 16u;
constexpr uint32_t kNumBuckets = 1u << kBucketBits;  // 65536 prefix buckets
constexpr float kScoreScale = 1000.0f;
constexpr uint32_t kClauseStartCp = static_cast<uint32_t>('^');

// Hard security caps to reject malformed / adversarial .sygr files
constexpr size_t kMaxFileBytes = 512ULL * 1024ULL * 1024ULL;  // 512 MB
constexpr uint64_t kMaxTableEntries = 50ULL * 1000ULL * 1000ULL;

#pragma pack(push, 1)
struct SygrHeader {
  uint32_t magic;
  uint32_t version;          // 1
  uint32_t max_order;        // 4
  uint32_t flags;
  float default_unigram_lp;  // OOV char log-prob (e.g. -14.0)
  float rear_penalty;        // optional end-of-sentence adjustment
  uint64_t counts[4];        // entry count for char 1..4-gram tables
  uint64_t typo_count;       // entry count for signed typo penalty table
  uint64_t table_offsets[5]; // byte offsets: [0..3]=char 1..4-gram, [4]=typo table
};

struct EntryWithBackoff {
  uint64_t hash;
  int16_t logp_q;     // log_e(P) * 1000
  int16_t backoff_q;  // log_e(alpha) * 1000
};

struct EntryLeaf {
  uint64_t hash;
  int16_t val_q;      // log_e(P) * 1000 or negative typo penalty * 1000
};
#pragma pack(pop)

static_assert(sizeof(SygrHeader) == 104, "SygrHeader must be 104 bytes");
static_assert(sizeof(EntryWithBackoff) == 12, "EntryWithBackoff must be 12 bytes");
static_assert(sizeof(EntryLeaf) == 10, "EntryLeaf must be 10 bytes");

inline uint32_t read_u32_unaligned(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, sizeof(uint32_t));
  return v;
}

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

inline uint64_t fnv1a_update_bytes(uint64_t h, const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= kFnvPrime;
  }
  return h;
}

inline uint64_t fnv1a_update_codepoints(uint64_t h, const uint32_t* cps, size_t n) {
  return fnv1a_update_bytes(h, reinterpret_cast<const uint8_t*>(cps), n * sizeof(uint32_t));
}

inline uint64_t finalize_hash(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

inline uint64_t hash_bytes(const uint8_t* data, size_t len) {
  return finalize_hash(fnv1a_update_bytes(kFnvOffsetBasis, data, len));
}

inline uint64_t hash_codepoints(const uint32_t* cps, size_t n) {
  return hash_bytes(reinterpret_cast<const uint8_t*>(cps), n * sizeof(uint32_t));
}

inline void utf8_to_codepoints(const char* s, std::vector<uint32_t>& out) {
  if (!s) return;
  const auto* p = reinterpret_cast<const uint8_t*>(s);
  while (*p) {
    uint32_t cp = 0;
    if (*p < 0x80) {
      cp = *p++;
    } else if ((*p & 0xE0) == 0xC0 && p[1]) {
      cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F);
      p += 2;
    } else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
      cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
      p += 3;
    } else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
      cp = ((*p & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
      p += 4;
    } else {
      ++p;
      continue;
    }
    out.push_back(cp);
  }
}

template <typename EntryT>
struct BucketedTable {
  const uint8_t* buckets = nullptr;  // kNumBuckets + 1 validated monotonic uint32_t offsets
  const EntryT* entries = nullptr;
  uint64_t count = 0;

  bool bind_and_validate(const uint8_t* base, size_t file_size, uint64_t off, uint64_t cnt) {
    if (cnt == 0) return true;
    constexpr size_t kBucketBytes = (kNumBuckets + 1) * sizeof(uint32_t);
    if (cnt > kMaxTableEntries || cnt > std::numeric_limits<uint32_t>::max()) return false;
    if (off < sizeof(SygrHeader) || off > file_size) return false;
    const size_t rem = file_size - static_cast<size_t>(off);
    if (rem < kBucketBytes) return false;
    if (cnt > (rem - kBucketBytes) / sizeof(EntryT)) return false;

    const uint8_t* b = base + off;
    if (read_u32_unaligned(b) != 0u ||
        read_u32_unaligned(b + kNumBuckets * sizeof(uint32_t)) != static_cast<uint32_t>(cnt)) {
      return false;
    }
    uint32_t prev = 0u;
    for (uint32_t i = 1; i <= kNumBuckets; ++i) {
      const uint32_t cur = read_u32_unaligned(b + i * sizeof(uint32_t));
      if (cur < prev) return false;
      prev = cur;
    }

    buckets = b;
    entries = reinterpret_cast<const EntryT*>(base + off + kBucketBytes);
    count = cnt;
    return true;
  }

  const EntryT* find(uint64_t h) const {
    if (!entries || count == 0) return nullptr;
    const uint32_t b = static_cast<uint32_t>(h >> (64 - kBucketBits));
    uint32_t lo = read_u32_unaligned(buckets + b * sizeof(uint32_t));
    uint32_t hi = read_u32_unaligned(buckets + (b + 1) * sizeof(uint32_t));
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1);
      const uint64_t mh = entries[mid].hash;
      if (mh < h) {
        lo = mid + 1;
      } else if (mh > h) {
        hi = mid;
      } else {
        return &entries[mid];
      }
    }
    return nullptr;
  }
};

}  // namespace

struct SygrModel {
  const uint8_t* data = nullptr;
  size_t file_size = 0;
#ifdef _WIN32
  HANDLE file_handle = INVALID_HANDLE_VALUE;
  HANDLE map_handle = nullptr;
#else
  int fd = -1;
#endif
  SygrHeader hdr{};
  BucketedTable<EntryWithBackoff> orders[3];  // char 1..3-gram (with backoff)
  BucketedTable<EntryLeaf> order4;            // char 4-gram leaf
  BucketedTable<EntryLeaf> typos;             // signed negative typo penalties
};

namespace {

inline bool is_clause_punct(uint32_t cp) {
  switch (cp) {
    case 0xFF0C:  // ，
    case 0x3002:  // 。
    case 0xFF01:  // ！
    case 0xFF1F:  // ？
    case 0xFF1B:  // ；
    case 0xFF1A:  // ：
    case 0x3001:  // 、
    case ',':
    case '.':
    case '!':
    case '?':
    case ';':
    case ':':
    case '\n':
    case '\r':
    case '\t':
      return true;
    default:
      return false;
  }
}

// Strictly decodes one valid UTF-8 codepoint ending at `end` (`end > begin`).
// Updates `end` to the start of the decoded codepoint on success; returns false on
// invalid or truncated UTF-8 so the caller can fall back to forward decoding.
inline bool decode_utf8_prev(const uint8_t* begin, const uint8_t*& end, uint32_t* cp_out) {
  const uint8_t* p = end - 1;
  const uint8_t b0 = *p;
  if (b0 < 0x80) {
    *cp_out = b0;
    end = p;
    return true;
  }
  if ((b0 & 0xC0) != 0x80) return false;

  size_t cont = 1;
  while (p > begin && cont < 3 && ((p[-1] & 0xC0) == 0x80)) {
    --p;
    ++cont;
  }
  if (p == begin) return false;
  --p;
  const uint8_t lead = *p;
  if (cont == 1 && (lead & 0xE0) == 0xC0) {
    *cp_out = ((lead & 0x1F) << 6) | (p[1] & 0x3F);
    end = p;
    return true;
  }
  if (cont == 2 && (lead & 0xF0) == 0xE0) {
    *cp_out = ((lead & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    end = p;
    return true;
  }
  if (cont == 3 && (lead & 0xF8) == 0xF0) {
    *cp_out = ((lead & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    end = p;
    return true;
  }
  return false;
}

inline void extract_context_tail_forward_fallback(const char* context, std::vector<uint32_t>& seq) {
  std::vector<uint32_t> ctx_cps;
  utf8_to_codepoints(context, ctx_cps);
  size_t start = ctx_cps.size();
  bool hit_punct = false;
  while (start > 0 && (ctx_cps.size() - start) < 4) {
    if (is_clause_punct(ctx_cps[start - 1])) {
      hit_punct = true;
      break;
    }
    --start;
  }
  if (hit_punct || start == 0) {
    seq.push_back(kClauseStartCp);
  }
  seq.insert(seq.end(), ctx_cps.begin() + static_cast<ptrdiff_t>(start), ctx_cps.end());
}

inline void extract_context_tail(const char* context, std::vector<uint32_t>& seq) {
  const auto* begin = reinterpret_cast<const uint8_t*>(context);
  const uint8_t* cur = begin + std::strlen(context);
  uint32_t tail[4];
  size_t tail_count = 0;
  bool hit_punct = false;

  while (cur > begin && tail_count < 4) {
    uint32_t cp = 0;
    if (!decode_utf8_prev(begin, cur, &cp)) {
      extract_context_tail_forward_fallback(context, seq);
      return;
    }
    if (is_clause_punct(cp)) {
      hit_punct = true;
      break;
    }
    tail[tail_count++] = cp;
  }

  // Verify up to 3 bytes immediately preceding `cur` form valid UTF-8 so a malformed lead
  // byte just before the tail window cannot have swallowed bytes across `cur` in forward
  // decoding, and so an invalid-only prefix before a 4-char tail matches `start == 0`.
  if (cur > begin) {
    const uint8_t* check = cur;
    const uint8_t* guard = (static_cast<size_t>(cur - begin) > 3) ? (cur - 3) : begin;
    while (check > guard) {
      uint32_t dummy = 0;
      if (!decode_utf8_prev(begin, check, &dummy)) {
        extract_context_tail_forward_fallback(context, seq);
        return;
      }
    }
  }

  if (hit_punct || cur == begin) {
    seq.push_back(kClauseStartCp);
  }
  for (size_t i = tail_count; i > 0; --i) {
    seq.push_back(tail[i - 1]);
  }
}

// Recursive Modified Kneser-Ney backoff log P(cp_cur | history) for char 1..4-gram
float mkn_char_logp(const SygrModel* m, const uint32_t* seq, size_t pos) {
  const size_t max_ctx = std::min<size_t>(pos, kMaxOrder - 1);
  const uint32_t* cur_cp = seq + pos;
  float accum_bo = 0.0f;
  for (int ctx_len = static_cast<int>(max_ctx); ctx_len >= 0; --ctx_len) {
    const size_t start = pos - static_cast<size_t>(ctx_len);
    const size_t n = static_cast<size_t>(ctx_len) + 1;
    const uint64_t prefix_h =
        fnv1a_update_codepoints(kFnvOffsetBasis, seq + start, static_cast<size_t>(ctx_len));
    const uint64_t h = finalize_hash(fnv1a_update_codepoints(prefix_h, cur_cp, 1));

    if (n == 4) {
      if (const auto* e = m->order4.find(h)) {
        return accum_bo + static_cast<float>(e->val_q) / kScoreScale;
      }
    } else {
      if (const auto* e = m->orders[n - 1].find(h)) {
        return accum_bo + static_cast<float>(e->logp_q) / kScoreScale;
      }
    }
    if (ctx_len > 0) {
      const uint64_t h_ctx = finalize_hash(prefix_h);
      if (const auto* ce = m->orders[ctx_len - 1].find(h_ctx)) {
        accum_bo += static_cast<float>(ce->backoff_q) / kScoreScale;
      }
    }
  }
  return accum_bo + m->hdr.default_unigram_lp;
}

}  // namespace

extern "C" {

SygrModel* sygr_model_load_mmap(const char* path) {
  if (!path || !*path) return nullptr;
  auto* m = new SygrModel();

#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wlen <= 0) { delete m; return nullptr; }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
  m->file_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (m->file_handle == INVALID_HANDLE_VALUE) { delete m; return nullptr; }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(m->file_handle, &sz) ||
      sz.QuadPart < static_cast<LONGLONG>(sizeof(SygrHeader)) ||
      static_cast<uint64_t>(sz.QuadPart) > kMaxFileBytes) {
    sygr_model_free(m); return nullptr;
  }
  m->file_size = static_cast<size_t>(sz.QuadPart);
  m->map_handle = CreateFileMappingW(m->file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m->map_handle) { sygr_model_free(m); return nullptr; }
  void* ptr = MapViewOfFile(m->map_handle, FILE_MAP_READ, 0, 0, 0);
  if (!ptr) { sygr_model_free(m); return nullptr; }
  m->data = static_cast<const uint8_t*>(ptr);
#else
  m->fd = ::open(path, O_RDONLY);
  if (m->fd < 0) { delete m; return nullptr; }
  struct stat st {};
  if (::fstat(m->fd, &st) != 0 ||
      !S_ISREG(st.st_mode) ||
      st.st_size < static_cast<off_t>(sizeof(SygrHeader)) ||
      static_cast<uint64_t>(st.st_size) > kMaxFileBytes) {
    sygr_model_free(m); return nullptr;
  }
  m->file_size = static_cast<size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, m->file_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
  if (ptr == MAP_FAILED) { sygr_model_free(m); return nullptr; }
  m->data = static_cast<const uint8_t*>(ptr);
#endif

  std::memcpy(&m->hdr, m->data, sizeof(SygrHeader));
  if (m->hdr.magic != kSygrMagic ||
      m->hdr.version != kSygrVersion ||
      m->hdr.max_order != kMaxOrder ||
      !std::isfinite(m->hdr.default_unigram_lp) ||
      m->hdr.default_unigram_lp > 0.0f || m->hdr.default_unigram_lp < -50.0f ||
      !std::isfinite(m->hdr.rear_penalty) ||
      std::fabs(m->hdr.rear_penalty) > 50.0f) {
    sygr_model_free(m);
    return nullptr;
  }

  for (int i = 0; i < 3; ++i) {
    if (!m->orders[i].bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[i], m->hdr.counts[i])) {
      sygr_model_free(m);
      return nullptr;
    }
  }
  if (!m->order4.bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[3], m->hdr.counts[3]) ||
      !m->typos.bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[4], m->hdr.typo_count)) {
    sygr_model_free(m);
    return nullptr;
  }

  return m;
}

void sygr_model_free(SygrModel* m) {
  if (!m) return;
#ifdef _WIN32
  if (m->data) UnmapViewOfFile(m->data);
  if (m->map_handle) CloseHandle(m->map_handle);
  if (m->file_handle != INVALID_HANDLE_VALUE) CloseHandle(m->file_handle);
#else
  if (m->data) ::munmap(const_cast<uint8_t*>(m->data), m->file_size);
  if (m->fd >= 0) ::close(m->fd);
#endif
  delete m;
}

double sygr_query(const SygrModel* m, const char* context, const char* word, int is_rear) {
  if (!m || !word || !*word) return 0.0;

  // Reused per thread: librime and the plugin call this thousands of times per keystroke on the
  // engine thread, so per-call vector allocation dominated short queries.
  thread_local std::vector<uint32_t> seq;
  seq.clear();
  if (context && *context) {
    extract_context_tail(context, seq);
  } else {
    seq.push_back(kClauseStartCp);
  }
  const size_t ctx_len = seq.size();
  utf8_to_codepoints(word, seq);
  const size_t total_len = seq.size();
  if (total_len == ctx_len) return 0.0;

  // Unnormalized per-character log-probability sum preserves the exact char-LM chain rule
  // across candidate segmentations so librime Poet compares full-sentence logP without
  // diluting multi-character words. Default kEdgeBasePenalty (-4.0) is near-optimal across
  // third-party schemas and can be overridden per schema via `songyan_grammar/edge_penalty`.
  constexpr double kEdgeBasePenalty = -4.0;
  double sum_logp = 0.0;
  for (size_t pos = ctx_len; pos < total_len; ++pos) {
    sum_logp += static_cast<double>(mkn_char_logp(m, seq.data(), pos));
  }
  double score = kEdgeBasePenalty + sum_logp;

  if (m->typos.count > 0) {
    for (size_t span = 2; span <= 4; ++span) {
      if (total_len < span) break;
      const size_t start_min = (ctx_len + 1 >= span) ? (ctx_len + 1 - span) : 0;
      const size_t start_max = total_len - span;
      for (size_t st = start_min; st <= start_max; ++st) {
        const uint64_t h = hash_codepoints(seq.data() + st, span);
        if (const auto* te = m->typos.find(h)) {
          score += static_cast<double>(te->val_q) / kScoreScale;
        }
      }
    }
  }

  if (is_rear && m->hdr.rear_penalty != 0.0f) {
    score += static_cast<double>(m->hdr.rear_penalty);
  }
  return score;
}

void sygr_model_stats(const SygrModel* m, SygrStats* out) {
  if (!m || !out) return;
  out->version = m->hdr.version;
  out->max_order = m->hdr.max_order;
  for (int i = 0; i < 4; ++i) out->counts[i] = m->hdr.counts[i];
  out->counts[4] = 0;
  out->counts[5] = 0;
  out->typo_count = m->hdr.typo_count;
  out->file_bytes = m->file_size;
}

}  // extern "C"
