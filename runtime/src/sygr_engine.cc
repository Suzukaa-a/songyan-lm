#include "songyan_grammar.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <bitset>
#include <mutex>
#endif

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

#ifdef __ANDROID__
// Align to both 4 and 16 KiB pages. Smaller hints suppress the kernel's
// neighboring reads and move cold faults to the next few words.
constexpr size_t kHintBytes = 128 * 1024;
constexpr size_t kMaxHints = 48 * 1024 * 1024 / kHintBytes;
#endif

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

constexpr uint64_t kHashSeed = 14695981039346656037ULL;

inline uint64_t hash_more(uint64_t h, const uint32_t* cps, size_t n) {
  const auto* data = reinterpret_cast<const uint8_t*>(cps);
  for (size_t i = 0; i < n * sizeof(uint32_t); ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

inline uint64_t hash_finish(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

inline uint64_t hash_codepoints(const uint32_t* cps, size_t n) {
  return hash_finish(hash_more(kHashSeed, cps, n));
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

  std::pair<uint32_t, uint32_t> range(uint64_t h) const {
    if (!count) return {0, 0};
    const uint32_t b = static_cast<uint32_t>(h >> (64 - kBucketBits));
    return {read_u32_unaligned(buckets + b * sizeof(uint32_t)),
            read_u32_unaligned(buckets + (b + 1) * sizeof(uint32_t))};
  }

  // The bits after the bucket number say how far into the sorted bucket a hash falls.
  uint32_t guess(uint64_t h, uint32_t lo, uint32_t hi) const {
    const auto fraction = static_cast<uint32_t>(h >> (64 - kBucketBits - 32));
    return lo + static_cast<uint32_t>((uint64_t(hi - lo) * fraction) >> 32);
  }

  const EntryT* find(uint64_t h) const {
    auto [lo, hi] = range(h);
    if (lo == hi) return nullptr;
    // A plain binary search misses the cache at almost every step of a mapped file. Starting
    // next to the entry and widening from there usually stays within one or two lines.
    const uint32_t start = guess(h, lo, hi);
    uint32_t step = 4;
    if (entries[start].hash < h) {
      lo = start + 1;
      while (hi - lo > step && entries[lo + step].hash < h) {
        lo += step + 1;
        step *= 2;
      }
      if (hi - lo > step) hi = lo + step + 1;
    } else {
      hi = start + 1;
      while (hi - lo > step && entries[hi - 1 - step].hash > h) {
        hi -= step + 1;
        step *= 2;
      }
      if (hi - lo > step) lo = hi - 1 - step;
    }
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
  uint64_t serial = 0;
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
#if defined(__APPLE__) || defined(__ANDROID__)
  // Only Poet on the Rime thread uses these hints. Retain one bit per file
  // page, never a word, a context or a pointer into the candidate list.
  struct GraphHints {
    std::vector<bool> issued;
    size_t count = 0;
    bool sampled = false;
    bool done = false;

    void finish() {
      done = true;
      std::vector<bool>().swap(issued);
    }
  };
  mutable GraphHints graph;
#endif
#ifdef __ANDROID__
  mutable std::mutex hint_mutex;
  mutable std::bitset<kMaxFileBytes / kHintBytes> hinted;
  mutable size_t hints_left = 0;
#endif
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

void set_context(std::vector<uint32_t>& seq, const char* context,
                 std::vector<uint32_t>& ctx_cps) {
  seq.clear();
  if (context && *context) {
    ctx_cps.clear();
    utf8_to_codepoints(context, ctx_cps);
    size_t start = ctx_cps.size();
    bool hit_punct = false;
    while (start > 0 && (ctx_cps.size() - start) < kMaxOrder) {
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
  } else {
    seq.push_back(kClauseStartCp);
  }
}

void set_context(std::vector<uint32_t>& seq, const char* context) {
  thread_local std::vector<uint32_t> ctx_cps;
  set_context(seq, context, ctx_cps);
}

// Recursive Modified Kneser-Ney backoff log P(cp_cur | history) for char 1..4-gram
float mkn_char_logp(const SygrModel* m, const uint32_t* seq, size_t pos) {
  const size_t max_ctx = std::min<size_t>(pos, kMaxOrder - 1);
  float accum_bo = 0.0f;
  for (int ctx_len = static_cast<int>(max_ctx); ctx_len >= 0; --ctx_len) {
    const size_t start = pos - static_cast<size_t>(ctx_len);
    const size_t n = static_cast<size_t>(ctx_len) + 1;
    // The history is looked up on its own when the whole n-gram is missing.
    const uint64_t history = hash_more(kHashSeed, seq + start, n - 1);
    const uint64_t h = hash_finish(hash_more(history, seq + pos, 1));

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
      if (const auto* ce = m->orders[ctx_len - 1].find(hash_finish(history))) {
        accum_bo += static_cast<float>(ce->backoff_q) / kScoreScale;
      }
    }
  }
  return accum_bo + m->hdr.default_unigram_lp;
}

}  // namespace

#if defined(__APPLE__) || defined(__ANDROID__)
bool sygr_wants_graph_prefetch(const SygrModel* m) {
  return m && m->fd >= 0 && !m->graph.done;
}

void sygr_prefetch_graph(const SygrModel* m, const std::vector<std::string>& contexts,
                         const std::vector<const std::string*>& words) {
  if (!sygr_wants_graph_prefetch(m)) return;
  auto& graph = m->graph;
  const size_t page_size = static_cast<size_t>(getpagesize());
  const size_t page_count = (m->file_size + page_size - 1) / page_size;
  if (graph.issued.empty()) graph.issued.resize(page_count);

  // Bound work at one reachable graph node. A cold sentence may need several
  // such nodes; stop planning once almost all pages have been requested.
  constexpr size_t kMaxBatchBytes = 32 * 1024 * 1024;
  const size_t limit = std::min(kMaxBatchBytes / page_size, page_count - graph.count);
  std::vector<uint32_t> pages;
  auto hint = [&](const auto& table, uint64_t hash) {
    const auto [lo, hi] = table.range(hash);
    if (lo == hi) return;
    // The search starts at the same estimate, so this is the page it will read.
    const auto offset =
        reinterpret_cast<const uint8_t*>(table.entries + table.guess(hash, lo, hi)) - m->data;
    const size_t page = offset / page_size;
    if (graph.issued[page] || pages.size() == limit) return;
    graph.issued[page] = true;
    pages.push_back(static_cast<uint32_t>(page));
  };
  std::vector<uint32_t> seq, context_cps;
  auto suffixes = [&](size_t end, size_t order) {
    // The unigram table is small. The expensive misses are higher orders.
    for (size_t n = 2; n <= std::min(order, end); ++n) {
      const auto hash = hash_codepoints(seq.data() + end - n, n);
      if (n == kMaxOrder) hint(m->order4, hash);
      else hint(m->orders[n - 1], hash);
    }
  };
  for (const auto& context : contexts) {
    set_context(seq, context.c_str(), context_cps);
    const size_t prefix = seq.size();
    suffixes(prefix, kMaxOrder - 1);
    for (const auto* word : words) {
      if (pages.size() == limit) break;
      seq.resize(prefix);
      utf8_to_codepoints(word->c_str(), seq);
      for (size_t end = prefix + 1; end <= seq.size() && pages.size() < limit; ++end)
        suffixes(end, kMaxOrder);
    }
    if (pages.size() == limit) break;
  }
  if (pages.empty()) return;

  // A fresh mapping often shares the previous keyboard's warm file cache.
  // Sample only pages in this batch, without fetching any file contents.
  constexpr size_t kSamples = 24;
  if (!graph.sampled && pages.size() >= kSamples) {
    graph.sampled = true;
    size_t warm = 0;
    for (size_t i = 0; i < kSamples; ++i) {
      const size_t page = pages[i * pages.size() / kSamples];
#ifdef __APPLE__
      char resident = 0;
#else
      unsigned char resident = 0;
#endif
      auto* addr = const_cast<uint8_t*>(m->data + page * page_size);
      if (mincore(addr, page_size, &resident) == 0 && (resident & 1)) ++warm;
    }
    if (warm >= kSamples - 1) {
      graph.finish();
      return;
    }
  }

  std::sort(pages.begin(), pages.end());
  for (size_t i = 0; i < pages.size();) {
    const size_t offset = pages[i] * page_size;
    size_t next = i + 1;
    while (next < pages.size() && pages[next] == pages[next - 1] + 1) ++next;
    const size_t length = std::min((next - i) * page_size, m->file_size - offset);
#ifdef __APPLE__
    struct radvisory advice{static_cast<off_t>(offset), static_cast<int>(length)};
    fcntl(m->fd, F_RDADVISE, &advice);
#else
    posix_fadvise(m->fd, offset, length, POSIX_FADV_WILLNEED);
#endif
    i = next;
  }
  graph.count += pages.size();
  if (graph.count >= page_count * 7 / 8) graph.finish();
}
#endif

static SygrModel* sygr_model_validate(SygrModel* m, sylm_load_status_t* out_status) {
  auto fail = [&](sylm_load_status_t st) -> SygrModel* {
    sygr_model_free(m);
    if (out_status) *out_status = st;
    return nullptr;
  };
  static std::atomic<uint64_t> serials{0};
  m->serial = ++serials;
  std::memcpy(&m->hdr, m->data, sizeof(SygrHeader));
  if (m->hdr.magic != kSygrMagic ||
      m->hdr.version != kSygrVersion ||
      m->hdr.max_order != kMaxOrder ||
      !std::isfinite(m->hdr.default_unigram_lp) ||
      m->hdr.default_unigram_lp > 0.0f || m->hdr.default_unigram_lp < -50.0f ||
      !std::isfinite(m->hdr.rear_penalty) ||
      std::fabs(m->hdr.rear_penalty) > 50.0f) {
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }

  for (int i = 0; i < 3; ++i) {
    if (!m->orders[i].bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[i], m->hdr.counts[i])) {
      return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    }
  }
  if (!m->order4.bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[3], m->hdr.counts[3]) ||
      !m->typos.bind_and_validate(m->data, m->file_size, m->hdr.table_offsets[4], m->hdr.typo_count)) {
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }

#ifdef __ANDROID__
  // A small grammar can fit within the byte cap and would keep planning
  // prefixes long after all of its useful pages are warm.
  m->hints_left = std::min(kMaxHints, m->file_size / (3 * kHintBytes));
#endif
  if (out_status) *out_status = SYLM_LOAD_OK;
  return m;
}

extern "C" {

SygrModel* sygr_model_load_fd(int fd) {
#ifdef _WIN32
  (void)fd;
  return nullptr;
#else
  if (fd < 0) return nullptr;
  struct stat st {};
  if (::fstat(fd, &st) != 0 ||
      !S_ISREG(st.st_mode) ||
      st.st_size < static_cast<off_t>(sizeof(SygrHeader)) ||
      static_cast<uint64_t>(st.st_size) > kMaxFileBytes) {
    return nullptr;
  }
  auto* m = new (std::nothrow) SygrModel();
  if (!m) return nullptr;
  m->fd = -1; // Caller retains ownership of fd; Linux mmap keeps backing inode pinned.
  m->file_size = static_cast<size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, m->file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) { sygr_model_free(m); return nullptr; }
  m->data = static_cast<const uint8_t*>(ptr);
  return sygr_model_validate(m, nullptr);
#endif
}

SygrModel* sygr_model_load_mmap(const char* path) {
  return sygr_model_load_mmap_ex(path, nullptr);
}

SygrModel* sygr_model_load_mmap_ex(const char* path, sylm_load_status_t* out_status) {
  auto fail = [&](sylm_load_status_t st) -> SygrModel* {
    if (out_status) *out_status = st;
    return nullptr;
  };
  if (!path || !*path) return fail(SYLM_LOAD_UNREADABLE);
  auto* m = new (std::nothrow) SygrModel();
  if (!m) return fail(SYLM_LOAD_OUT_OF_MEMORY);

#ifdef _WIN32
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wlen <= 0) { delete m; return fail(SYLM_LOAD_UNREADABLE); }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
  m->file_handle = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (m->file_handle == INVALID_HANDLE_VALUE) {
    delete m;
    return fail(SYLM_LOAD_UNREADABLE);
  }
  LARGE_INTEGER sz;
  if (!GetFileSizeEx(m->file_handle, &sz)) {
    sygr_model_free(m);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  if (sz.QuadPart < static_cast<LONGLONG>(sizeof(SygrHeader)) ||
      static_cast<uint64_t>(sz.QuadPart) > kMaxFileBytes) {
    sygr_model_free(m);
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  m->file_size = static_cast<size_t>(sz.QuadPart);
  m->map_handle = CreateFileMappingW(m->file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!m->map_handle) {
    DWORD err = GetLastError();
    sygr_model_free(m);
    if (err == ERROR_NOT_ENOUGH_MEMORY || err == ERROR_OUTOFMEMORY) {
      return fail(SYLM_LOAD_OUT_OF_MEMORY);
    }
    return fail(SYLM_LOAD_UNREADABLE);
  }
  void* ptr = MapViewOfFile(m->map_handle, FILE_MAP_READ, 0, 0, 0);
  if (!ptr) {
    DWORD err = GetLastError();
    sygr_model_free(m);
    if (err == ERROR_NOT_ENOUGH_MEMORY || err == ERROR_OUTOFMEMORY) {
      return fail(SYLM_LOAD_OUT_OF_MEMORY);
    }
    return fail(SYLM_LOAD_UNREADABLE);
  }
  m->data = static_cast<const uint8_t*>(ptr);
#else
  m->fd = ::open(path, O_RDONLY);
  if (m->fd < 0) {
    int err = errno;
    delete m;
    if (err == ENOMEM) return fail(SYLM_LOAD_OUT_OF_MEMORY);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  struct stat st {};
  if (::fstat(m->fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    sygr_model_free(m);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  if (st.st_size < static_cast<off_t>(sizeof(SygrHeader)) ||
      static_cast<uint64_t>(st.st_size) > kMaxFileBytes) {
    sygr_model_free(m);
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  m->file_size = static_cast<size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, m->file_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
  if (ptr == MAP_FAILED) {
    int err = errno;
    sygr_model_free(m);
    if (err == ENOMEM) return fail(SYLM_LOAD_OUT_OF_MEMORY);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  m->data = static_cast<const uint8_t*>(ptr);
#endif

  return sygr_model_validate(m, out_status);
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

#ifdef __ANDROID__
void sygr_prefetch_prefix(const SygrModel* m, const char* context,
                          const char* const* words, size_t count) {
  if (!m || m->fd < 0 || !count) return;
  // Hints are disposable. Never delay a reader waiting on another batch.
  std::unique_lock<std::mutex> lock(m->hint_mutex, std::try_to_lock);
  if (!lock || !m->hints_left) return;

  auto hint = [&](const auto& table, uint64_t hash) {
    const auto [lo, hi] = table.range(hash);
    if (lo == hi) return;
    const size_t first = (reinterpret_cast<const uint8_t*>(table.entries + lo) - m->data) / kHintBytes;
    const size_t last = (reinterpret_cast<const uint8_t*>(table.entries + hi) - m->data - 1) / kHintBytes;
    // A skewed bucket in an imported model must not consume the whole budget.
    if (last > first + 3) return;
    for (size_t block = first; block <= last && m->hints_left; ++block) {
      if (m->hinted[block]) continue;
      m->hinted.set(block);
      --m->hints_left;
      const size_t offset = block * kHintBytes;
      posix_fadvise(m->fd, offset, std::min(kHintBytes, m->file_size - offset), POSIX_FADV_WILLNEED);
    }
  };
  std::vector<uint32_t> seq;
  auto suffixes = [&](size_t end, size_t order) {
    for (size_t n = 1; n <= std::min(order, end) && m->hints_left; ++n) {
      const uint64_t hash = hash_codepoints(seq.data() + end - n, n);
      if (n == kMaxOrder) hint(m->order4, hash);
      else hint(m->orders[n - 1], hash);
    }
  };
  auto plan = [&](const char* left) {
    set_context(seq, left);
    const size_t prefix = seq.size();
    // The preceding suffixes supply backoff weights for the first character.
    suffixes(prefix, kMaxOrder - 1);
    for (size_t i = 0; i < count && m->hints_left; ++i) {
      seq.resize(prefix);
      utf8_to_codepoints(words[i], seq);
      for (size_t end = prefix + 1; end <= seq.size() && m->hints_left; ++end)
        suffixes(end, kMaxOrder);
    }
  };
  plan(nullptr);
  if (m->hints_left && context && *context) plan(context);
}
#endif

uint64_t sygr_model_serial(const SygrModel* m) { return m ? m->serial : 0; }

double sygr_query(const SygrModel* m, const char* context, const char* word, int is_rear) {
  if (!m || !word || !*word) return 0.0;

  // Reused per thread: librime and the plugin call this thousands of times per keystroke on the
  // engine thread, so per-call vector allocation dominated short queries.
  thread_local std::vector<uint32_t> seq;
  set_context(seq, context);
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
