// Zero-dependency C++20 + ARM64 NEON inference runtime for SongyanOmni v10.
// Supports zero-copy mmap (path or POSIX fd+offset+length) of .sybase ("SYBS"),
// modular language packs .sypack ("SYPK"), and speech modules .syasr ("SYAS").

#include "songyan_omni_v10.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#include <pthread.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <cerrno>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <sys/auxv.h>
#include <sys/resource.h>
#endif
#endif

#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(SYV10_FORCE_SCALAR)
#define SYV10_USE_NEON 1
#include <arm_neon.h>
#else
#define SYV10_USE_NEON 0
#endif

#if SYV10_USE_NEON && defined(__aarch64__)
#define SYV10_USE_AARCH64_NEON 1
#else
#define SYV10_USE_AARCH64_NEON 0
#endif

// Enable ARMv8.2-A SDOT kernels both when compiled with +dotprod (Apple Silicon / iOS)
// AND via runtime HWCAP_ASIMDDP dispatch on baseline arm64-v8a Linux/Android builds.
#if SYV10_USE_AARCH64_NEON && !defined(SYV10_FORCE_NO_DOTPROD)
#if defined(__ARM_FEATURE_DOTPROD)
#define SYV10_USE_DOTPROD 1
#define SYV10_DOTPROD_ATTR
#elif defined(__linux__) || defined(__APPLE__)
#define SYV10_USE_DOTPROD 1
#define SYV10_RUNTIME_DOTPROD 1
#define SYV10_DOTPROD_ATTR __attribute__((target("dotprod")))
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
#else
#define SYV10_USE_DOTPROD 0
#endif
#else
#define SYV10_USE_DOTPROD 0
#endif

// Enable ARMv8.6-A I8MM (vmmlaq_s32) 2x4 int8 matrix-multiply tiles on Apple M2+/A16+ and
// modern Android arm64-v8a SoCs via runtime detection (0.0 drift vs SDOT W4A15).
#if SYV10_USE_DOTPROD && !defined(SYV10_FORCE_NO_I8MM) && \
    (defined(__ARM_FEATURE_MATMUL_INT8) ||                \
     (defined(__clang__) && __clang_major__ >= 13) ||     \
     (defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11))
#define SYV10_USE_I8MM 1
#if defined(__ARM_FEATURE_MATMUL_INT8)
#define SYV10_I8MM_ATTR
#else
#define SYV10_RUNTIME_I8MM 1
#define SYV10_I8MM_ATTR __attribute__((target("i8mm")))
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1UL << 13)
#endif
#endif
#else
#define SYV10_USE_I8MM 0
#endif

#if SYV10_USE_AARCH64_NEON && defined(__ARM_FP16_FORMAT_IEEE)
#define SYV10_USE_FP16_INTRIN 1
#else
#define SYV10_USE_FP16_INTRIN 0
#endif

namespace {

constexpr size_t kAlign = 64;
constexpr uint32_t kFormatVersion = 1;
constexpr size_t kSybaseHeaderSize = 320;
constexpr size_t kSypackHeaderSize = 256;
constexpr size_t kSyasrHeaderSize = 256;
constexpr size_t kTensorEntrySize = 96;

constexpr uint32_t kVocabSize = 24576;
constexpr uint32_t kByteOffset = 32;
constexpr uint32_t kCharStart = 288;
constexpr uint32_t kCharCount = 13800;
constexpr uint32_t kAsciiStart = 14088;
constexpr uint32_t kAsciiCount = 8000;
constexpr uint32_t kPhoneticStart = 22088;
constexpr uint32_t kPhoneticCount = 1200;

constexpr uint32_t kBFlagUseQkNorm = 1u << 0;
constexpr uint32_t kBFlagUseValueResidual = 1u << 1;
constexpr uint32_t kBFlagUseBoundaryConv1d = 1u << 2;
constexpr uint32_t kBFlagQatHadamard = 1u << 3;

constexpr uint32_t kPFlagHasEngram = 1u << 0;
constexpr uint32_t kPFlagQatHadamard = 1u << 2;

constexpr uint32_t kAFlagHasSpeechFfn = 1u << 0;
constexpr uint32_t kAFlagHasAuxCtc = 1u << 1;
constexpr uint32_t kAFlagHasAsrCtrlEmbeds = 1u << 3;
constexpr uint32_t kAFlagHasAttnLora = 1u << 4;
constexpr uint32_t kAFlagHasFfnLora = 1u << 5;

constexpr uint32_t kDTypeF32 = 0;
constexpr uint32_t kDTypeF16 = 1;
constexpr uint32_t kDTypeQ8Row = 2;
constexpr uint32_t kDTypeQ8G32 = 3;
constexpr uint32_t kDTypeQ4G32 = 4;
constexpr uint32_t kDTypeQ3G32 = 5;

constexpr uint32_t kTFlagHadamard = 1u << 0;
constexpr uint32_t kTFlagFp32Scales = 1u << 1;

constexpr float kInvSqrt32 = 0.17677669529663688f;

// Deterministic prime multipliers matching model.py EngramPackTable._hash_indices.
constexpr uint64_t kEngramPrimesA[4] = {0x9E3779B1ULL, 0x85EBCA77ULL, 0xC2B2AE3DULL, 0x27D4EB2FULL};
constexpr uint64_t kEngramPrimesB[4] = {0x165667B1ULL, 0xD6E8FEB9ULL, 0xA24BAED5ULL, 0x9FB21C65ULL};
constexpr uint64_t kEngramPrimesC[4] = {0x517CC1B7ULL, 0x2545F491ULL, 0x94D049BBULL, 0xBF58476DULL};

// ---------------------------------------------------------------------------
// Integrity primitives: IEEE CRC32 and FIPS 180-4 SHA-256 (zero external deps)
// ---------------------------------------------------------------------------

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
  static const std::array<uint32_t, 256> kTable = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc = kTable[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

class Sha256 {
 public:
  void update(const uint8_t* data, size_t len) {
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    size_t i = 0;
    if (buf_len_ > 0) {
      size_t take = std::min(len, size_t{64} - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take;
      i += take;
      if (buf_len_ == 64) {
        compress(buf_);
        buf_len_ = 0;
      }
    }
    while (i + 64 <= len) {
      compress(data + i);
      i += 64;
    }
    if (i < len) {
      buf_len_ = len - i;
      std::memcpy(buf_, data + i, buf_len_);
    }
  }

  void finalize(uint8_t out[32]) {
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
      compress(buf_);
      buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    for (int k = 0; k < 8; ++k) {
      buf_[56 + k] = static_cast<uint8_t>((total_bits_ >> (56 - k * 8)) & 0xFFu);
    }
    compress(buf_);
    for (int i = 0; i < 8; ++i) {
      out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
      out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
      out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
      out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
    }
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void compress(const uint8_t block[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
        0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
        0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
        0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
        0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
        0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t t1 = h + s1 + ch + kK[i] + w[i];
      uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = s0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf_[64] = {};
  size_t buf_len_ = 0;
  uint64_t total_bits_ = 0;
};

void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]) {
  Sha256 ctx;
  ctx.update(data, len);
  ctx.finalize(out);
}

// ---------------------------------------------------------------------------
// Portable zero-copy mmap region (path or POSIX fd + arbitrary offset + len)
// ---------------------------------------------------------------------------

struct MappedRegion {
  void* raw_ptr = nullptr;
  size_t raw_size = 0;
  void* owned_aligned_buf = nullptr;
  const uint8_t* view = nullptr;
  size_t view_size = 0;

  MappedRegion() = default;
  MappedRegion(const MappedRegion&) = delete;
  MappedRegion& operator=(const MappedRegion&) = delete;
  MappedRegion(MappedRegion&& o) noexcept
      : raw_ptr(o.raw_ptr),
        raw_size(o.raw_size),
        owned_aligned_buf(o.owned_aligned_buf),
        view(o.view),
        view_size(o.view_size) {
    o.raw_ptr = nullptr;
    o.raw_size = 0;
    o.owned_aligned_buf = nullptr;
    o.view = nullptr;
    o.view_size = 0;
  }
  MappedRegion& operator=(MappedRegion&& o) noexcept {
    if (this != &o) {
      unmap();
      raw_ptr = o.raw_ptr;
      raw_size = o.raw_size;
      owned_aligned_buf = o.owned_aligned_buf;
      view = o.view;
      view_size = o.view_size;
      o.raw_ptr = nullptr;
      o.raw_size = 0;
      o.owned_aligned_buf = nullptr;
      o.view = nullptr;
      o.view_size = 0;
    }
    return *this;
  }
  ~MappedRegion() { unmap(); }

  void unmap() {
    if (raw_ptr) {
#if defined(_WIN32)
      UnmapViewOfFile(raw_ptr);
#else
      if (raw_ptr != MAP_FAILED) munmap(raw_ptr, raw_size);
#endif
      raw_ptr = nullptr;
      raw_size = 0;
    }
    if (owned_aligned_buf) {
#if defined(_WIN32)
      _aligned_free(owned_aligned_buf);
#else
      std::free(owned_aligned_buf);
#endif
      owned_aligned_buf = nullptr;
    }
    view = nullptr;
    view_size = 0;
  }
};

// Demand-paged anonymous mmap buffer for large transient session pools (KV cache, Trie pools,
// batch scratch). Unlike Apple libmalloc medium zones (which pin freed 1-6 MB std::vector pages
// in phys_footprint even after pressure relief), munmap() immediately returns dirty pages to the
// OS kernel on syv10_session_trim_memory() and avoids upfront page-faulting unused pool slots.
template <typename T>
struct AnonBuffer {
#if defined(_WIN32)
  std::vector<T> vec;
  T* data() { return vec.data(); }
  const T* data() const { return vec.data(); }
  size_t size() const { return vec.size(); }
  bool empty() const { return vec.empty(); }
  T& operator[](size_t i) { return vec[i]; }
  const T& operator[](size_t i) const { return vec[i]; }
  void resize_uninit(size_t n) { vec.resize(n); }
  void release() { std::vector<T>().swap(vec); }
  void swap(AnonBuffer& o) noexcept { vec.swap(o.vec); }
#else
  T* ptr = nullptr;
  size_t elem_count = 0;
  size_t mapped_bytes = 0;

  AnonBuffer() = default;
  AnonBuffer(const AnonBuffer&) = delete;
  AnonBuffer& operator=(const AnonBuffer&) = delete;
  AnonBuffer(AnonBuffer&& o) noexcept
      : ptr(o.ptr), elem_count(o.elem_count), mapped_bytes(o.mapped_bytes) {
    o.ptr = nullptr;
    o.elem_count = 0;
    o.mapped_bytes = 0;
  }
  AnonBuffer& operator=(AnonBuffer&& o) noexcept {
    if (this != &o) {
      release();
      ptr = o.ptr;
      elem_count = o.elem_count;
      mapped_bytes = o.mapped_bytes;
      o.ptr = nullptr;
      o.elem_count = 0;
      o.mapped_bytes = 0;
    }
    return *this;
  }
  ~AnonBuffer() { release(); }

  T* data() { return ptr; }
  const T* data() const { return ptr; }
  size_t size() const { return elem_count; }
  bool empty() const { return elem_count == 0; }
  T& operator[](size_t i) { return ptr[i]; }
  const T& operator[](size_t i) const { return ptr[i]; }

  void resize_uninit(size_t n) {
    if (n == 0) {
      release();
      return;
    }
    static const size_t kPage = []() -> size_t {
      long p = sysconf(_SC_PAGESIZE);
      return (p > 0) ? static_cast<size_t>(p) : 4096u;
    }();
    const size_t bytes = n * sizeof(T);
    const size_t mbytes = (bytes + kPage - 1u) & ~(kPage - 1u);
    if (ptr && mbytes <= mapped_bytes) {
      elem_count = n;
      return;
    }
#if defined(MAP_ANONYMOUS)
    constexpr int kAnonFlag = MAP_PRIVATE | MAP_ANONYMOUS;
#else
    constexpr int kAnonFlag = MAP_PRIVATE | MAP_ANON;
#endif
    void* mem = mmap(nullptr, mbytes, PROT_READ | PROT_WRITE, kAnonFlag, -1, 0);
    if (mem == MAP_FAILED) {
      std::abort();
    }
    release();
    ptr = static_cast<T*>(mem);
    elem_count = n;
    mapped_bytes = mbytes;
  }

  void release() {
    if (ptr && mapped_bytes > 0) {
      munmap(ptr, mapped_bytes);
    }
    ptr = nullptr;
    elem_count = 0;
    mapped_bytes = 0;
  }

  void swap(AnonBuffer& o) noexcept {
    std::swap(ptr, o.ptr);
    std::swap(elem_count, o.elem_count);
    std::swap(mapped_bytes, o.mapped_bytes);
  }
#endif
};

// Copies UTF-8 text into dst[0..dst_cap-1] without splitting any multi-byte UTF-8 sequence.
inline size_t copy_utf8_trunc(char* dst, size_t dst_cap, std::string_view src) {
  if (!dst || dst_cap == 0) return 0;
  size_t n = std::min(src.size(), dst_cap - 1);
  if (n < src.size()) {
    // Walk back past any incomplete trailing UTF-8 sequence.
    while (n > 0 && (static_cast<unsigned char>(src[n]) & 0xC0u) == 0x80u) {
      --n;
    }
  }
  if (n > 0) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
  return n;
}

syv10_status_t map_file_fd(int fd, uint64_t offset, uint64_t length, MappedRegion& out) {
#if defined(_WIN32)
  (void)fd;
  (void)offset;
  (void)length;
  (void)out;
  return SYV10_ERR_IO;
#else
  if (fd < 0) return SYV10_ERR_INVALID_ARG;
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) return SYV10_ERR_IO;
  const uint64_t fsize = static_cast<uint64_t>(st.st_size);
  if (offset > fsize) return SYV10_ERR_IO;
  const uint64_t avail = fsize - offset;
  const uint64_t map_len = (length == 0) ? avail : length;
  if (map_len == 0 || map_len > avail) return SYV10_ERR_IO;

  // Align offset down to page boundary so Android AssetFileDescriptor offsets work cleanly.
  long page_sz_raw = sysconf(_SC_PAGESIZE);
  const uint64_t page_sz = (page_sz_raw > 0) ? static_cast<uint64_t>(page_sz_raw) : 4096ULL;
  const uint64_t aligned_off = (offset / page_sz) * page_sz;
  const uint64_t delta = offset - aligned_off;
  const uint64_t total_map = delta + map_len;
  if (total_map > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return SYV10_ERR_OOM;

  void* ptr = mmap(nullptr, static_cast<size_t>(total_map), PROT_READ, MAP_PRIVATE, fd,
                   static_cast<off_t>(aligned_off));
  if (ptr == MAP_FAILED) return SYV10_ERR_IO;
  out.unmap();
  const uint8_t* mapped_view = static_cast<const uint8_t*>(ptr) + static_cast<size_t>(delta);
  // Keep strict zero-copy read-only mmap whenever the container offset is 16-byte aligned
  // (all standard files and zipalign APK assets). For arbitrary unaligned fd offsets, copy once
  // into a 64-byte aligned buffer so typed FP32/FP16/NEON loads never invoke misaligned-pointer UB.
  if ((reinterpret_cast<uintptr_t>(mapped_view) & 15u) != 0) {
    void* aligned_buf = nullptr;
    if (posix_memalign(&aligned_buf, kAlign, static_cast<size_t>(map_len)) != 0 || !aligned_buf) {
      munmap(ptr, static_cast<size_t>(total_map));
      return SYV10_ERR_OOM;
    }
    std::memcpy(aligned_buf, mapped_view, static_cast<size_t>(map_len));
    munmap(ptr, static_cast<size_t>(total_map));
    out.owned_aligned_buf = aligned_buf;
    out.view = static_cast<const uint8_t*>(aligned_buf);
    out.view_size = static_cast<size_t>(map_len);
    return SYV10_OK;
  }
  out.raw_ptr = ptr;
  out.raw_size = static_cast<size_t>(total_map);
  out.view = mapped_view;
  out.view_size = static_cast<size_t>(map_len);
  return SYV10_OK;
#endif
}

syv10_status_t map_file_path(const char* path, MappedRegion& out) {
  if (!path || !*path) return SYV10_ERR_INVALID_ARG;
#if defined(_WIN32)
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wlen <= 0) return SYV10_ERR_IO;
  std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
  HANDLE hfile = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hfile == INVALID_HANDLE_VALUE) return SYV10_ERR_IO;
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(hfile, &li) || li.QuadPart <= 0) {
    CloseHandle(hfile);
    return SYV10_ERR_IO;
  }
  HANDLE hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(hfile);
  if (!hmap) return SYV10_ERR_IO;
  void* ptr = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(hmap);
  if (!ptr) return SYV10_ERR_IO;
  out.unmap();
  out.raw_ptr = ptr;
  out.raw_size = static_cast<size_t>(li.QuadPart);
  out.view = static_cast<const uint8_t*>(ptr);
  out.view_size = static_cast<size_t>(li.QuadPart);
  return SYV10_OK;
#else
  int fd = open(path, O_RDONLY);
  if (fd < 0) return SYV10_ERR_IO;
  syv10_status_t st = map_file_fd(fd, 0, 0, out);
  close(fd);
  return st;
#endif
}

// ---------------------------------------------------------------------------
// On-disk binary headers (natural alignment, verified via static_assert)
// ---------------------------------------------------------------------------

struct SybaseHeader {
  char magic[4];
  uint32_t version;
  uint32_t header_size;
  uint32_t header_crc32;
  uint64_t total_file_size;
  uint32_t payload_crc32;
  uint32_t flags;
  uint8_t arch_hash[32];
  uint8_t payload_sha256[32];
  uint32_t vocab_size;
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t shared_ffn_dim;
  uint32_t pack_ffn_dim;
  uint32_t max_seq_len;
  uint32_t mhc_streams;
  uint32_t mhc_sinkhorn_iters;
  uint32_t conv_kernel_size;
  uint32_t qat_group_size;
  uint32_t qat_bits;
  uint32_t router_top_k;
  uint32_t engram_num_buckets;
  uint32_t engram_dim;
  uint32_t engram_num_heads;
  uint64_t engram_layer_mask;
  float rope_theta;
  float rms_norm_eps;
  float router_temperature;
  float lm_head_bias;
  uint32_t num_embedded_packs;
  uint32_t num_tensors;
  uint64_t tok_offset;
  uint64_t tok_size;
  uint64_t tensor_dir_offset;
  uint64_t tensor_dir_bytes;
  char tier[16];
  char embedded_pack_names[4][12];
  uint8_t reserved[24];
};
static_assert(sizeof(SybaseHeader) == kSybaseHeaderSize, "SybaseHeader must be 320 bytes");

struct SypackHeader {
  char magic[4];
  uint32_t version;
  uint32_t header_size;
  uint32_t header_crc32;
  uint64_t total_file_size;
  uint32_t payload_crc32;
  uint32_t flags;
  uint8_t base_arch_hash[32];
  uint8_t payload_sha256[32];
  char pack_name[32];
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t pack_ffn_dim;
  uint32_t qat_group_size;
  uint32_t qat_bits;
  uint32_t engram_num_buckets;
  uint32_t engram_dim;
  uint32_t engram_num_heads;
  uint64_t engram_layer_mask;
  uint32_t num_tensors;
  uint32_t reserved0;
  uint64_t tensor_dir_offset;
  uint64_t tensor_dir_bytes;
  uint64_t sygr_offset;
  uint64_t sygr_bytes;
  uint8_t reserved[48];
};
static_assert(sizeof(SypackHeader) == kSypackHeaderSize, "SypackHeader must be 256 bytes");

struct SyasrHeader {
  char magic[4];
  uint32_t version;
  uint32_t header_size;
  uint32_t header_crc32;
  uint64_t total_file_size;
  uint32_t payload_crc32;
  uint32_t flags;
  uint8_t base_arch_hash[32];
  uint8_t payload_sha256[32];
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t audio_encoder_dim;
  uint32_t num_tap_layers;
  uint32_t audio_projector_experts;
  uint32_t audio_projector_ffn_dim;
  uint32_t speech_pack_ffn_dim;
  uint32_t qat_group_size;
  uint32_t qat_bits;
  uint32_t num_tensors;
  uint32_t tap_layer_indices[8];
  uint64_t tensor_dir_offset;
  uint64_t tensor_dir_bytes;
  float rms_norm_eps;
  uint32_t reserved0;
  uint8_t reserved[64];
};
static_assert(sizeof(SyasrHeader) == kSyasrHeaderSize, "SyasrHeader must be 256 bytes");

struct TensorEntryDisk {
  char name[48];
  uint32_t dtype;
  uint32_t flags;
  uint32_t rows;
  uint32_t cols;
  uint64_t data_offset;
  uint64_t data_bytes;
  uint64_t scales_offset;
  uint64_t scales_bytes;
};
static_assert(sizeof(TensorEntryDisk) == kTensorEntrySize, "TensorEntryDisk must be 96 bytes");

struct TensorView {
  const uint8_t* data = nullptr;
  const uint8_t* scales = nullptr;
  uint32_t dtype = kDTypeF32;
  uint32_t flags = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;

  bool valid() const { return data != nullptr; }
  bool hadamard() const { return (flags & kTFlagHadamard) != 0; }
  bool fp32_scales() const { return (flags & kTFlagFp32Scales) != 0; }
  const float* f32() const { return reinterpret_cast<const float*>(data); }
  const uint16_t* f16() const { return reinterpret_cast<const uint16_t*>(data); }
  const int8_t* i8() const { return reinterpret_cast<const int8_t*>(data); }
  const float* scales_f32() const { return reinterpret_cast<const float*>(scales); }
  const uint16_t* scales_f16() const { return reinterpret_cast<const uint16_t*>(scales); }
};

template <typename Hdr>
syv10_status_t verify_header_and_payload(const MappedRegion& reg, const char expected_magic[4],
                                         uint32_t expected_hdr_size, uint32_t load_flags,
                                         Hdr& out_hdr) {
  if (reg.view_size < expected_hdr_size) return SYV10_ERR_FORMAT;
  std::memcpy(&out_hdr, reg.view, sizeof(Hdr));
  if (std::memcmp(out_hdr.magic, expected_magic, 4) != 0) return SYV10_ERR_FORMAT;
  if (out_hdr.version != kFormatVersion || out_hdr.header_size != expected_hdr_size) {
    return SYV10_ERR_FORMAT;
  }
  Hdr copy = out_hdr;
  copy.header_crc32 = 0;
  uint32_t calc_hcrc = crc32_ieee(reinterpret_cast<const uint8_t*>(&copy), sizeof(Hdr));
  if (calc_hcrc != out_hdr.header_crc32) return SYV10_ERR_INTEGRITY;

  if (out_hdr.total_file_size < expected_hdr_size || out_hdr.total_file_size > reg.view_size) {
    return SYV10_ERR_FORMAT;
  }

  const uint8_t* payload = reg.view + expected_hdr_size;
  const size_t payload_len = static_cast<size_t>(out_hdr.total_file_size - expected_hdr_size);
  if (load_flags & SYV10_LOAD_VERIFY_CRC32) {
    if (crc32_ieee(payload, payload_len) != out_hdr.payload_crc32) return SYV10_ERR_INTEGRITY;
  }
  if (load_flags & SYV10_LOAD_VERIFY_SHA256) {
    uint8_t digest[32];
    sha256_bytes(payload, payload_len, digest);
    if (std::memcmp(digest, out_hdr.payload_sha256, 32) != 0) return SYV10_ERR_INTEGRITY;
  }
  return SYV10_OK;
}

syv10_status_t parse_tensor_directory(const uint8_t* base, uint64_t total_size, uint64_t dir_off,
                                      uint64_t dir_bytes, uint32_t num_tensors,
                                      std::unordered_map<std::string, TensorView>& out_map) {
  if (dir_bytes != static_cast<uint64_t>(num_tensors) * kTensorEntrySize) return SYV10_ERR_FORMAT;
  if (dir_off > total_size || dir_bytes > total_size - dir_off) return SYV10_ERR_FORMAT;
  out_map.clear();
  out_map.reserve(num_tensors);

  for (uint32_t i = 0; i < num_tensors; ++i) {
    TensorEntryDisk e{};
    std::memcpy(&e, base + dir_off + static_cast<uint64_t>(i) * kTensorEntrySize, sizeof(e));
    e.name[47] = '\0';
    if (e.name[0] == '\0' || e.rows == 0 || e.cols == 0) return SYV10_ERR_FORMAT;
    if ((e.data_offset % kAlign) != 0) return SYV10_ERR_FORMAT;
    if (e.data_offset > total_size || e.data_bytes > total_size - e.data_offset) {
      return SYV10_ERR_FORMAT;
    }
    if (e.scales_bytes > 0) {
      if ((e.scales_offset % kAlign) != 0) return SYV10_ERR_FORMAT;
      if (e.scales_offset > total_size || e.scales_bytes > total_size - e.scales_offset) {
        return SYV10_ERR_FORMAT;
      }
    }

    // Validate expected byte lengths per dtype so malformed files fail closed before any read.
    const uint64_t elem_count = static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.cols);
    uint64_t req_data = 0;
    uint64_t req_scales = 0;
    switch (e.dtype) {
      case kDTypeF32:
        req_data = elem_count * 4ULL;
        break;
      case kDTypeF16:
        req_data = elem_count * 2ULL;
        break;
      case kDTypeQ8Row:
        req_data = elem_count;
        req_scales = static_cast<uint64_t>(e.rows) * 4ULL;
        break;
      case kDTypeQ8G32:
        if ((e.cols % 32u) != 0) return SYV10_ERR_FORMAT;
        req_data = elem_count;
        req_scales = static_cast<uint64_t>(e.rows) * (e.cols / 32u) *
                     ((e.flags & kTFlagFp32Scales) ? 4ULL : 2ULL);
        break;
      case kDTypeQ4G32:
        if ((e.cols % 32u) != 0) return SYV10_ERR_FORMAT;
        req_data = static_cast<uint64_t>(e.rows) * (e.cols / 2u);
        req_scales = static_cast<uint64_t>(e.rows) * (e.cols / 32u) *
                     ((e.flags & kTFlagFp32Scales) ? 4ULL : 2ULL);
        break;
      case kDTypeQ3G32:
        if ((e.cols % 32u) != 0) return SYV10_ERR_FORMAT;
        req_data = static_cast<uint64_t>(e.rows) * (e.cols / 32u) * 12ULL;
        req_scales = static_cast<uint64_t>(e.rows) * (e.cols / 32u) *
                     ((e.flags & kTFlagFp32Scales) ? 4ULL : 2ULL);
        break;
      default:
        return SYV10_ERR_FORMAT;
    }
    if (e.data_bytes != req_data || e.scales_bytes != req_scales) return SYV10_ERR_FORMAT;

    TensorView tv;
    tv.data = base + e.data_offset;
    tv.scales = (e.scales_bytes > 0) ? (base + e.scales_offset) : nullptr;
    tv.dtype = e.dtype;
    tv.flags = e.flags;
    tv.rows = e.rows;
    tv.cols = e.cols;
    out_map.emplace(std::string(e.name), tv);
  }
  return SYV10_OK;
}

bool take_tensor(const std::unordered_map<std::string, TensorView>& map, const std::string& key,
                 uint32_t exp_rows, uint32_t exp_cols, TensorView& out,
                 bool require_fp32 = false) {
  auto it = map.find(key);
  if (it == map.end()) return false;
  const TensorView& tv = it->second;
  if (tv.rows != exp_rows || tv.cols != exp_cols) return false;
  if (require_fp32 && tv.dtype != kDTypeF32) return false;
  out = tv;
  return true;
}

// ---------------------------------------------------------------------------
// FP16 <-> FP32 conversion & math / SIMD kernels (ARM64 NEON + portable fallback)
// ---------------------------------------------------------------------------

inline float fp16_to_fp32(uint16_t h) {
#if SYV10_USE_FP16_INTRIN
  __fp16 f;
  std::memcpy(&f, &h, sizeof(f));
  return static_cast<float>(f);
#else
  uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

#if !SYV10_USE_FP16_INTRIN
inline uint16_t fp32_to_fp16(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
    return static_cast<uint16_t>(sign | half_m);
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint32_t half_m = (mant + 0x1000u) >> 13;
  if (half_m == 0x400u) {
    half_m = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
}
#endif

inline void fp32_to_fp16_vec(const float* src, uint16_t* dst, uint32_t n) {
#if SYV10_USE_FP16_INTRIN
  __fp16* dh = reinterpret_cast<__fp16*>(dst);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
    float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
    vst1q_f16(dh + i, vcombine_f16(lo, hi));
  }
  for (; i < n; ++i) dh[i] = static_cast<__fp16>(src[i]);
#else
  for (uint32_t i = 0; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
#endif
}

inline float read_group_scale(const TensorView& tv, size_t idx) {
  float s = tv.fp32_scales() ? tv.scales_f32()[idx] : fp16_to_fp32(tv.scales_f16()[idx]);
  return (s < 1e-6f) ? 1e-6f : s;
}

inline float sigmoid_f(float x) {
  if (x >= 0.0f) {
    float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  float z = std::exp(x);
  return z / (1.0f + z);
}

inline float silu_f(float x) { return x * sigmoid_f(x); }

#if SYV10_USE_AARCH64_NEON
// High-precision (~1.5e-7 rel err) vectorized expf for ARM64 NEON, clamped to [-87.3365, +87.3365]
// so exponent scaling never underflows/overflows IEEE float32.
inline float32x4_t exp4_fast_neon(float32x4_t x) {
  const float32x4_t lo = vdupq_n_f32(-87.33654475f);
  const float32x4_t hi = vdupq_n_f32(87.33654475f);
  x = vmaxq_f32(vminq_f32(x, hi), lo);
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  int32x4_t ki = vcvtnq_s32_f32(vmulq_f32(x, log2e));
  float32x4_t kf = vcvtq_f32_s32(ki);
  float32x4_t r = vfmsq_f32(vfmsq_f32(x, kf, ln2_hi), kf, ln2_lo);

  float32x4_t p = vdupq_n_f32(0.0013888889f);
  p = vfmaq_f32(vdupq_n_f32(0.0083333338f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.0416666679f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.1666666716f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

  float32x4_t pow2k = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
  return vmulq_f32(p, pow2k);
}
#endif

// Vectorized log-sum-exp over logits[0..len-1] using fast NEON expf (5x faster on V=24576).
inline float log_sum_exp_vec(const float* logits, uint32_t len, float max_l) {
#if SYV10_USE_AARCH64_NEON
  const float32x4_t vmax = vdupq_n_f32(max_l);
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  uint32_t v = 0;
  for (; v + 8 <= len; v += 8) {
    s0 = vaddq_f32(s0, exp4_fast_neon(vsubq_f32(vld1q_f32(logits + v), vmax)));
    s1 = vaddq_f32(s1, exp4_fast_neon(vsubq_f32(vld1q_f32(logits + v + 4), vmax)));
  }
  float sum_e = vaddvq_f32(vaddq_f32(s0, s1));
  for (; v < len; ++v) sum_e += std::exp(logits[v] - max_l);
  return max_l + std::log(sum_e);
#else
  float sum_e = 0.0f;
  for (uint32_t v = 0; v < len; ++v) sum_e += std::exp(logits[v] - max_l);
  return max_l + std::log(sum_e);
#endif
}

inline float max_vec_f32(const float* x, uint32_t len) {
#if SYV10_USE_AARCH64_NEON
  float32x4_t m0 = vdupq_n_f32(-1e30f);
  float32x4_t m1 = vdupq_n_f32(-1e30f);
  uint32_t i = 0;
  for (; i + 8 <= len; i += 8) {
    m0 = vmaxq_f32(m0, vld1q_f32(x + i));
    m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
  }
  float ml = vmaxvq_f32(vmaxq_f32(m0, m1));
  for (; i < len; ++i) {
    if (x[i] > ml) ml = x[i];
  }
  return ml;
#else
  float ml = -1e30f;
  for (uint32_t i = 0; i < len; ++i) {
    if (x[i] > ml) ml = x[i];
  }
  return ml;
#endif
}

// Vectorized in-place softmax over scores[0..len-1] using fast NEON expf (returns inv_sum).
inline void softmax_inplace(float* scores, uint32_t len, float max_s) {
#if SYV10_USE_AARCH64_NEON
  const float32x4_t vmax = vdupq_n_f32(max_s);
  float32x4_t vsum = vdupq_n_f32(0.0f);
  uint32_t t = 0;
  for (; t + 4 <= len; t += 4) {
    float32x4_t e = exp4_fast_neon(vsubq_f32(vld1q_f32(scores + t), vmax));
    vst1q_f32(scores + t, e);
    vsum = vaddq_f32(vsum, e);
  }
  float sum_e = vaddvq_f32(vsum);
  for (; t < len; ++t) {
    float e = std::exp(scores[t] - max_s);
    scores[t] = e;
    sum_e += e;
  }
  const float inv_e = 1.0f / sum_e;
  const float32x4_t vinv = vdupq_n_f32(inv_e);
  t = 0;
  for (; t + 4 <= len; t += 4) {
    vst1q_f32(scores + t, vmulq_f32(vld1q_f32(scores + t), vinv));
  }
  for (; t < len; ++t) scores[t] *= inv_e;
#else
  float sum_e = 0.0f;
  for (uint32_t t = 0; t < len; ++t) {
    float e = std::exp(scores[t] - max_s);
    scores[t] = e;
    sum_e += e;
  }
  const float inv_e = 1.0f / sum_e;
  for (uint32_t t = 0; t < len; ++t) scores[t] *= inv_e;
#endif
}

// Fused SwiGLU gate activation: gate[i] = silu(gate[i]) * up[i].
inline void silu_mul_vec(float* gate, const float* up, uint32_t n) {
#if SYV10_USE_AARCH64_NEON
  const float32x4_t one = vdupq_n_f32(1.0f);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    float32x4_t g0 = vld1q_f32(gate + i);
    float32x4_t g1 = vld1q_f32(gate + i + 4);
    float32x4_t u0 = vld1q_f32(up + i);
    float32x4_t u1 = vld1q_f32(up + i + 4);
    float32x4_t e0 = exp4_fast_neon(vnegq_f32(g0));
    float32x4_t e1 = exp4_fast_neon(vnegq_f32(g1));
    float32x4_t s0 = vdivq_f32(g0, vaddq_f32(one, e0));
    float32x4_t s1 = vdivq_f32(g1, vaddq_f32(one, e1));
    vst1q_f32(gate + i, vmulq_f32(s0, u0));
    vst1q_f32(gate + i + 4, vmulq_f32(s1, u1));
  }
  for (; i < n; ++i) gate[i] = silu_f(gate[i]) * up[i];
#else
  for (uint32_t i = 0; i < n; ++i) gate[i] = silu_f(gate[i]) * up[i];
#endif
}

inline float dot_fp32(const float* a, const float* b, uint32_t n) {
#if SYV10_USE_NEON
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  float32x4_t sum4 = vaddq_f32(acc0, acc1);
#if SYV10_USE_AARCH64_NEON
  float sum = vaddvq_f32(sum4);
#else
  float32x2_t p = vadd_f32(vget_low_f32(sum4), vget_high_f32(sum4));
  p = vpadd_f32(p, p);
  float sum = vget_lane_f32(p, 0);
#endif
  for (; i < n; ++i) sum += a[i] * b[i];
  return sum;
#else
  float sum = 0.0f;
  for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
#endif
}

inline void rms_norm(const float* x, const float* w, uint32_t n, float eps, float* out) {
  float ss = dot_fp32(x, x, n);
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
#if SYV10_USE_NEON
  float32x4_t vinv = vdupq_n_f32(inv);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
  }
  for (; i + 4 <= n; i += 4) {
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
  }
  for (; i < n; ++i) out[i] = x[i] * inv * w[i];
#else
  for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
#endif
}

// Block-32 normalized Fast Walsh-Hadamard Transform: out_g = in_g @ H_32.
inline void fwht32_block(const float* in, float* out) {
#if SYV10_USE_AARCH64_NEON
  float32x4_t v0 = vld1q_f32(in + 0);
  float32x4_t v1 = vld1q_f32(in + 4);
  float32x4_t v2 = vld1q_f32(in + 8);
  float32x4_t v3 = vld1q_f32(in + 12);
  float32x4_t v4 = vld1q_f32(in + 16);
  float32x4_t v5 = vld1q_f32(in + 20);
  float32x4_t v6 = vld1q_f32(in + 24);
  float32x4_t v7 = vld1q_f32(in + 28);

  auto stage12 = [](float32x4_t v) -> float32x4_t {
    float32x4_t even = vuzp1q_f32(v, v);
    float32x4_t odd = vuzp2q_f32(v, v);
    v = vzip1q_f32(vaddq_f32(even, odd), vsubq_f32(even, odd));
    float32x2_t lo = vget_low_f32(v);
    float32x2_t hi = vget_high_f32(v);
    return vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi));
  };

  v0 = stage12(v0);
  v1 = stage12(v1);
  v2 = stage12(v2);
  v3 = stage12(v3);
  v4 = stage12(v4);
  v5 = stage12(v5);
  v6 = stage12(v6);
  v7 = stage12(v7);

  auto bfly = [](float32x4_t& a, float32x4_t& b) {
    float32x4_t s = vaddq_f32(a, b);
    float32x4_t d = vsubq_f32(a, b);
    a = s;
    b = d;
  };
  bfly(v0, v1);
  bfly(v2, v3);
  bfly(v4, v5);
  bfly(v6, v7);
  bfly(v0, v2);
  bfly(v1, v3);
  bfly(v4, v6);
  bfly(v5, v7);
  bfly(v0, v4);
  bfly(v1, v5);
  bfly(v2, v6);
  bfly(v3, v7);

  float32x4_t vs = vdupq_n_f32(kInvSqrt32);
  vst1q_f32(out + 0, vmulq_f32(v0, vs));
  vst1q_f32(out + 4, vmulq_f32(v1, vs));
  vst1q_f32(out + 8, vmulq_f32(v2, vs));
  vst1q_f32(out + 12, vmulq_f32(v3, vs));
  vst1q_f32(out + 16, vmulq_f32(v4, vs));
  vst1q_f32(out + 20, vmulq_f32(v5, vs));
  vst1q_f32(out + 24, vmulq_f32(v6, vs));
  vst1q_f32(out + 28, vmulq_f32(v7, vs));
#else
  float buf[32];
  std::memcpy(buf, in, sizeof(buf));
  for (uint32_t stride = 1; stride < 32; stride <<= 1) {
    for (uint32_t base = 0; base < 32; base += stride * 2) {
      for (uint32_t i = 0; i < stride; ++i) {
        float a = buf[base + i];
        float b = buf[base + i + stride];
        buf[base + i] = a + b;
        buf[base + i + stride] = a - b;
      }
    }
  }
  for (uint32_t i = 0; i < 32; ++i) out[i] = buf[i] * kInvSqrt32;
#endif
}

inline void fwht32_vec(const float* in, float* out, uint32_t cols) {
  for (uint32_t g = 0; g < cols; g += 32) {
    fwht32_block(in + g, out + g);
  }
}

// W4A32 ARM NEON FMA Group-32 INT4 dot product (portable across ARMv8.0+, armeabi-v7a, scalar).
inline float dot_q4_g32_row(const uint8_t* w_row, const TensorView& tv, size_t scale_base,
                            const float* x, uint32_t n_groups) {
#if SYV10_USE_NEON
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float32x4_t row_acc0 = vdupq_n_f32(0.0f);
  float32x4_t row_acc1 = vdupq_n_f32(0.0f);
  for (uint32_t g = 0; g < n_groups; ++g) {
    uint8x16_t p = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), bias8);
    const float* xg = x + g * 32;

    int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    int16x8_t lo1 = vmovl_s8(vget_high_s8(w_lo));
    int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));
    int16x8_t hi1 = vmovl_s8(vget_high_s8(w_hi));

    float32x4_t g0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xg + 0));
    float32x4_t g1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xg + 4));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xg + 8));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xg + 12));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xg + 16));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xg + 20));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xg + 24));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xg + 28));

    float ws = read_group_scale(tv, scale_base + g);
    row_acc0 = vfmaq_n_f32(row_acc0, g0, ws);
    row_acc1 = vfmaq_n_f32(row_acc1, g1, ws);
  }
  float32x4_t sum4 = vaddq_f32(row_acc0, row_acc1);
#if SYV10_USE_AARCH64_NEON
  return vaddvq_f32(sum4);
#else
  float32x2_t p = vadd_f32(vget_low_f32(sum4), vget_high_f32(sum4));
  p = vpadd_f32(p, p);
  return vget_lane_f32(p, 0);
#endif
#else
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint8_t* p = w_row + g * 16;
    const float* xg = x + g * 32;
    float gsum = 0.0f;
    for (uint32_t j = 0; j < 16; ++j) {
      int w_lo = static_cast<int>(p[j] & 0x0Fu) - 8;
      int w_hi = static_cast<int>(p[j] >> 4) - 8;
      gsum += static_cast<float>(w_lo) * xg[j] + static_cast<float>(w_hi) * xg[j + 16];
    }
    row_sum += gsum * read_group_scale(tv, scale_base + g);
  }
  return row_sum;
#endif
}

#if !SYV10_USE_DOTPROD || defined(SYV10_RUNTIME_DOTPROD)
inline void dot_q4_g32_row4(const uint8_t* w_row, const TensorView& tv, size_t scale_base,
                            const float* const x[4], uint32_t n_groups, float out4[4]) {
#if SYV10_USE_NEON
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  float32x4_t acc2 = vdupq_n_f32(0.0f);
  float32x4_t acc3 = vdupq_n_f32(0.0f);
  for (uint32_t g = 0; g < n_groups; ++g) {
    uint8x16_t p = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), bias8);
    int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    int16x8_t lo1 = vmovl_s8(vget_high_s8(w_lo));
    int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));
    int16x8_t hi1 = vmovl_s8(vget_high_s8(w_hi));

    float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0)));
    float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0)));
    float32x4_t wf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1)));
    float32x4_t wf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1)));
    float32x4_t wf4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0)));
    float32x4_t wf5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0)));
    float32x4_t wf6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1)));
    float32x4_t wf7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1)));

    const uint32_t off = g * 32;
    const float ws = read_group_scale(tv, scale_base + g);

    auto accum_one = [&](float32x4_t& acc, const float* xb) {
      float32x4_t g0 = vmulq_f32(wf0, vld1q_f32(xb + 0));
      float32x4_t g1 = vmulq_f32(wf1, vld1q_f32(xb + 4));
      g0 = vfmaq_f32(g0, wf2, vld1q_f32(xb + 8));
      g1 = vfmaq_f32(g1, wf3, vld1q_f32(xb + 12));
      g0 = vfmaq_f32(g0, wf4, vld1q_f32(xb + 16));
      g1 = vfmaq_f32(g1, wf5, vld1q_f32(xb + 20));
      g0 = vfmaq_f32(g0, wf6, vld1q_f32(xb + 24));
      g1 = vfmaq_f32(g1, wf7, vld1q_f32(xb + 28));
      acc = vfmaq_n_f32(acc, vaddq_f32(g0, g1), ws);
    };
    accum_one(acc0, x[0] + off);
    accum_one(acc1, x[1] + off);
    accum_one(acc2, x[2] + off);
    accum_one(acc3, x[3] + off);
  }
#if SYV10_USE_AARCH64_NEON
  out4[0] = vaddvq_f32(acc0);
  out4[1] = vaddvq_f32(acc1);
  out4[2] = vaddvq_f32(acc2);
  out4[3] = vaddvq_f32(acc3);
#else
  auto hsum = [](float32x4_t v) {
    float32x2_t p = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    p = vpadd_f32(p, p);
    return vget_lane_f32(p, 0);
  };
  out4[0] = hsum(acc0);
  out4[1] = hsum(acc1);
  out4[2] = hsum(acc2);
  out4[3] = hsum(acc3);
#endif
#else
  for (int b = 0; b < 4; ++b) {
    out4[b] = dot_q4_g32_row(w_row, tv, scale_base, x[b], n_groups);
  }
#endif
}
#endif

inline void unpack_q3_g32(const uint8_t* p12, int8_t out32[32]) {
  for (int k = 0; k < 4; ++k) {
    uint32_t v = static_cast<uint32_t>(p12[k * 3 + 0]) |
                 (static_cast<uint32_t>(p12[k * 3 + 1]) << 8) |
                 (static_cast<uint32_t>(p12[k * 3 + 2]) << 16);
    int8_t* dst = out32 + k * 8;
    for (int j = 0; j < 8; ++j) {
      dst[j] = static_cast<int8_t>(static_cast<int>((v >> (j * 3)) & 0x7u) - 4);
    }
  }
}

inline float dot_q3_g32_row(const uint8_t* w_row, const TensorView& tv, size_t scale_base,
                            const float* x, uint32_t n_groups) {
  int8_t w32[32];
#if SYV10_USE_NEON
  float32x4_t row_acc0 = vdupq_n_f32(0.0f);
  float32x4_t row_acc1 = vdupq_n_f32(0.0f);
  for (uint32_t g = 0; g < n_groups; ++g) {
    unpack_q3_g32(w_row + g * 12, w32);
    const float* xg = x + g * 32;
    int8x16_t w_lo = vld1q_s8(w32);
    int8x16_t w_hi = vld1q_s8(w32 + 16);
    int16x8_t lo0 = vmovl_s8(vget_low_s8(w_lo));
    int16x8_t lo1 = vmovl_s8(vget_high_s8(w_lo));
    int16x8_t hi0 = vmovl_s8(vget_low_s8(w_hi));
    int16x8_t hi1 = vmovl_s8(vget_high_s8(w_hi));

    float32x4_t g0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xg + 0));
    float32x4_t g1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xg + 4));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xg + 8));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xg + 12));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xg + 16));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xg + 20));
    g0 = vfmaq_f32(g0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xg + 24));
    g1 = vfmaq_f32(g1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xg + 28));

    float ws = read_group_scale(tv, scale_base + g);
    row_acc0 = vfmaq_n_f32(row_acc0, g0, ws);
    row_acc1 = vfmaq_n_f32(row_acc1, g1, ws);
  }
  float32x4_t sum4 = vaddq_f32(row_acc0, row_acc1);
#if SYV10_USE_AARCH64_NEON
  return vaddvq_f32(sum4);
#else
  float32x2_t p = vadd_f32(vget_low_f32(sum4), vget_high_f32(sum4));
  p = vpadd_f32(p, p);
  return vget_lane_f32(p, 0);
#endif
#else
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    unpack_q3_g32(w_row + g * 12, w32);
    const float* xg = x + g * 32;
    float gsum = 0.0f;
    for (int j = 0; j < 32; ++j) gsum += static_cast<float>(w32[j]) * xg[j];
    row_sum += gsum * read_group_scale(tv, scale_base + g);
  }
  return row_sum;
#endif
}

inline float dot_f16_row(const uint16_t* w_row, const float* x, uint32_t cols) {
#if SYV10_USE_FP16_INTRIN
  const __fp16* wh = reinterpret_cast<const __fp16*>(w_row);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    float16x8_t h8 = vld1q_f16(wh + i);
    acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(h8)), vld1q_f32(x + i));
    acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(h8)), vld1q_f32(x + i + 4));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; i < cols; ++i) sum += static_cast<float>(wh[i]) * x[i];
  return sum;
#else
  float sum = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) sum += fp16_to_fp32(w_row[i]) * x[i];
  return sum;
#endif
}

inline float dot_q8_row_fp32(const int8_t* w_row, float w_scale, const float* x, uint32_t cols) {
#if SYV10_USE_NEON
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    int8x8_t w8 = vld1_s8(w_row + i);
    int16x8_t w16 = vmovl_s8(w8);
    float32x4_t wf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
    float32x4_t wf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
    acc0 = vfmaq_f32(acc0, wf0, vld1q_f32(x + i));
    acc1 = vfmaq_f32(acc1, wf1, vld1q_f32(x + i + 4));
  }
  float32x4_t s4 = vaddq_f32(acc0, acc1);
#if SYV10_USE_AARCH64_NEON
  float sum = vaddvq_f32(s4);
#else
  float32x2_t p = vadd_f32(vget_low_f32(s4), vget_high_f32(s4));
  p = vpadd_f32(p, p);
  float sum = vget_lane_f32(p, 0);
#endif
  for (; i < cols; ++i) sum += static_cast<float>(w_row[i]) * x[i];
  return sum * w_scale;
#else
  float sum = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) sum += static_cast<float>(w_row[i]) * x[i];
  return sum * w_scale;
#endif
}

inline float dot_q8_g32_row_fp32(const int8_t* w_row, const TensorView& tv, size_t scale_base,
                                 const float* x, uint32_t n_groups) {
  float sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    sum += dot_q8_row_fp32(w_row + g * 32, read_group_scale(tv, scale_base + g), x + g * 32, 32);
  }
  return sum;
}

inline void dequant_row(const TensorView& tv, uint32_t row, float* out) {
  const uint32_t C = tv.cols;
  switch (tv.dtype) {
    case kDTypeF32:
      std::memcpy(out, tv.f32() + static_cast<size_t>(row) * C, sizeof(float) * C);
      return;
    case kDTypeF16: {
      const uint16_t* p = tv.f16() + static_cast<size_t>(row) * C;
#if SYV10_USE_FP16_INTRIN
      const __fp16* ph = reinterpret_cast<const __fp16*>(p);
      uint32_t i = 0;
      for (; i + 8 <= C; i += 8) {
        float16x8_t h8 = vld1q_f16(ph + i);
        vst1q_f32(out + i, vcvt_f32_f16(vget_low_f16(h8)));
        vst1q_f32(out + i + 4, vcvt_f32_f16(vget_high_f16(h8)));
      }
      for (; i < C; ++i) out[i] = static_cast<float>(ph[i]);
#else
      for (uint32_t i = 0; i < C; ++i) out[i] = fp16_to_fp32(p[i]);
#endif
      return;
    }
    case kDTypeQ8Row: {
      const int8_t* p = tv.i8() + static_cast<size_t>(row) * C;
      float s = tv.scales_f32()[row];
#if SYV10_USE_NEON
      float32x4_t vs = vdupq_n_f32(s);
      uint32_t i = 0;
      for (; i + 8 <= C; i += 8) {
        int16x8_t w16 = vmovl_s8(vld1_s8(p + i));
        vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))), vs));
        vst1q_f32(out + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), vs));
      }
      for (; i < C; ++i) out[i] = static_cast<float>(p[i]) * s;
#else
      for (uint32_t i = 0; i < C; ++i) out[i] = static_cast<float>(p[i]) * s;
#endif
      return;
    }
    case kDTypeQ8G32: {
      const uint32_t ng = C / 32;
      const int8_t* p = tv.i8() + static_cast<size_t>(row) * C;
      const size_t sb = static_cast<size_t>(row) * ng;
      for (uint32_t g = 0; g < ng; ++g) {
        float s = read_group_scale(tv, sb + g);
        for (uint32_t i = 0; i < 32; ++i) out[g * 32 + i] = static_cast<float>(p[g * 32 + i]) * s;
      }
      return;
    }
    default:
      std::memset(out, 0, sizeof(float) * C);
      return;
  }
}

inline float dot_matrix_row(const TensorView& tv, uint32_t row, const float* x) {
  const uint32_t C = tv.cols;
  switch (tv.dtype) {
    case kDTypeF32:
      return dot_fp32(tv.f32() + static_cast<size_t>(row) * C, x, C);
    case kDTypeF16:
      return dot_f16_row(tv.f16() + static_cast<size_t>(row) * C, x, C);
    case kDTypeQ8Row:
      return dot_q8_row_fp32(tv.i8() + static_cast<size_t>(row) * C, tv.scales_f32()[row], x, C);
    case kDTypeQ8G32:
      return dot_q8_g32_row_fp32(tv.i8() + static_cast<size_t>(row) * C, tv,
                                 static_cast<size_t>(row) * (C / 32), x, C / 32);
    default:
      return 0.0f;
  }
}

// Race-free low-jitter persistent thread pool for CPU GEMM/GEMV parallelization.
// Packs (epoch << 8) | active into a single atomic with monotonic try_claim(prev < ep)
// so delayed workers can never claim or touch a superseded dispatch's stack context.
class Syv10ThreadPool {
 public:
  static constexpr uint32_t kMaxThreads = 8;

  static Syv10ThreadPool& instance() {
    static Syv10ThreadPool* pool = new Syv10ThreadPool();
    return *pool;
  }

  static uint32_t default_threads() {
    if (const char* env = std::getenv("SYV10_NUM_THREADS")) {
      int v = std::atoi(env);
      if (v >= 1 && v <= static_cast<int>(kMaxThreads)) return static_cast<uint32_t>(v);
    }
#if defined(__APPLE__)
    // Prefer performance core count on Apple Silicon / iOS so E-cores don't bottleneck barriers.
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
      return std::min<uint32_t>(4u, static_cast<uint32_t>(pcores));
    }
#endif
    uint32_t hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    return std::min<uint32_t>(hc, 4u);
  }

  template <typename Fn>
  void parallel_for_items(uint32_t total_items, uint32_t min_items_per_thread, uint32_t max_threads,
                          Fn&& fn) {
    if (max_threads <= 1 || total_items < min_items_per_thread * 2 || in_worker_) {
      fn(0, total_items);
      return;
    }
    const uint32_t cap = std::min<uint32_t>(max_threads, kMaxThreads);
    const uint32_t active = std::min<uint32_t>(cap, total_items / min_items_per_thread);
    if (active <= 1) {
      fn(0, total_items);
      return;
    }
    ensure_workers(active);
    if (busy_.test_and_set(std::memory_order_acquire)) {
      fn(0, total_items);
      return;
    }
    struct BusyGuard {
      std::atomic_flag& flag;
      ~BusyGuard() { flag.clear(std::memory_order_release); }
    } guard{busy_};

    struct Ctx {
      uint32_t total;
      uint32_t active;
      std::remove_reference_t<Fn>* fn;
    } ctx{total_items, active, &fn};

    dispatch(
        active,
        [](void* raw, uint32_t tid) {
          const auto* c = static_cast<const Ctx*>(raw);
          uint32_t begin = (c->total * tid) / c->active;
          uint32_t end = (c->total * (tid + 1)) / c->active;
          if (begin < end) (*c->fn)(begin, end);
        },
        &ctx);
  }

  template <typename Fn>
  void parallel_for_rows_aligned(uint32_t total_rows, uint32_t align, uint32_t min_rows_per_thread,
                                 uint32_t max_threads, Fn&& fn) {
    if (max_threads <= 1 || total_rows < min_rows_per_thread * 2 || in_worker_) {
      fn(0, total_rows);
      return;
    }
    const uint32_t cap = std::min<uint32_t>(max_threads, kMaxThreads);
    const uint32_t active = std::min<uint32_t>(cap, total_rows / min_rows_per_thread);
    if (active <= 1) {
      fn(0, total_rows);
      return;
    }
    ensure_workers(active);
    if (busy_.test_and_set(std::memory_order_acquire)) {
      fn(0, total_rows);
      return;
    }
    struct BusyGuard {
      std::atomic_flag& flag;
      ~BusyGuard() { flag.clear(std::memory_order_release); }
    } guard{busy_};

    struct Ctx {
      uint32_t total;
      uint32_t align;
      uint32_t active;
      std::remove_reference_t<Fn>* fn;
    } ctx{total_rows, align, active, &fn};

    dispatch(
        active,
        [](void* raw, uint32_t tid) {
          const auto* c = static_cast<const Ctx*>(raw);
          const uint32_t blocks = c->total / c->align;
          uint32_t begin = ((blocks * tid) / c->active) * c->align;
          uint32_t end =
              (tid + 1u == c->active) ? c->total : (((blocks * (tid + 1u)) / c->active) * c->align);
          if (begin < end) (*c->fn)(begin, end);
        },
        &ctx);
  }

  template <typename Fn>
  void parallel_for_rows(uint32_t total_rows, uint32_t min_rows_per_thread, uint32_t max_threads,
                         Fn&& fn) {
    // Align split boundaries to 4-row tiles so every row executes the exact same 4-row SIMD
    // lane path regardless of thread count (guarantees 0.0 1-thread vs N-thread drift).
    parallel_for_rows_aligned(total_rows, 4u, min_rows_per_thread, max_threads,
                              std::forward<Fn>(fn));
  }

 private:
  using TaskFn = void (*)(void*, uint32_t);
  static inline thread_local bool in_worker_ = false;

  std::mutex init_mu_;
  std::vector<std::thread> workers_;
  std::atomic<uint32_t> spawned_threads_{1};  // includes caller thread 0
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
#if defined(__APPLE__)
  qos_class_t creator_qos_ = QOS_CLASS_USER_INTERACTIVE;
#elif defined(__linux__)
  int creator_nice_ = 0;
#endif

  // Packed state: (epoch << 8) | active_threads.
  std::atomic<uint64_t> epoch_and_active_{0};
  std::atomic<uint32_t> done_count_{0};
  std::atomic<uint64_t> claimed_epoch_[kMaxThreads] = {};
  TaskFn current_fn_ = nullptr;
  void* current_ctx_ = nullptr;

  std::mutex sleep_mu_;
  std::condition_variable sleep_cv_;
  std::atomic<uint32_t> sleeping_count_{0};

  static inline void cpu_yield() {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
  }

  void ensure_workers(uint32_t needed_total) {
    if (spawned_threads_.load(std::memory_order_acquire) >= needed_total) return;
    std::lock_guard<std::mutex> lk(init_mu_);
    uint32_t cur = spawned_threads_.load(std::memory_order_relaxed);
    if (cur == 1) {
#if defined(__APPLE__)
      qos_class_t q = qos_class_self();
      creator_qos_ = (q >= QOS_CLASS_USER_INITIATED) ? q : QOS_CLASS_USER_INTERACTIVE;
#elif defined(__linux__)
      errno = 0;
      int nv = getpriority(PRIO_PROCESS, 0);
      creator_nice_ = (errno == 0) ? nv : 0;
#endif
    }
    while (cur < needed_total && cur < kMaxThreads) {
      uint32_t tid = cur;
      workers_.emplace_back([this, tid]() { worker_loop(tid); });
      ++cur;
      spawned_threads_.store(cur, std::memory_order_release);
    }
  }

  // Strictly monotonic claim: succeeds only if this chunk has not yet been claimed for ep or newer.
  bool try_claim(uint32_t tid, uint64_t ep) {
    uint64_t prev = claimed_epoch_[tid].load(std::memory_order_relaxed);
    while (prev < ep) {
      if (claimed_epoch_[tid].compare_exchange_weak(prev, ep, std::memory_order_acq_rel,
                                                    std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void dispatch(uint32_t active, TaskFn fn, void* ctx) {
    current_fn_ = fn;
    current_ctx_ = ctx;
    done_count_.store(0, std::memory_order_relaxed);
    const uint64_t next_ep = (epoch_and_active_.load(std::memory_order_relaxed) >> 8) + 1;
    const uint64_t next_state = (next_ep << 8) | static_cast<uint64_t>(active);
    // seq_cst pairs with worker's seq_cst sleeping_count_ increment to forbid ARM64 lost wakeups.
    epoch_and_active_.store(next_state, std::memory_order_seq_cst);
    if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(sleep_mu_);
      sleep_cv_.notify_all();
    }
    if (try_claim(0, next_ep)) {
      fn(ctx, 0);
      done_count_.fetch_add(1, std::memory_order_release);
    }
    for (uint32_t t = 1; t < active; ++t) {
      if (try_claim(t, next_ep)) {
        fn(ctx, t);
        done_count_.fetch_add(1, std::memory_order_release);
      }
    }
    while (done_count_.load(std::memory_order_acquire) < active) {
      cpu_yield();
    }
  }

  void worker_loop(uint32_t tid) {
    in_worker_ = true;
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(creator_qos_, 0);
#elif defined(__linux__)
    if (creator_nice_ != 0) (void)setpriority(PRIO_PROCESS, 0, creator_nice_);
#endif
    uint64_t seen = epoch_and_active_.load(std::memory_order_acquire);
    for (;;) {
      uint64_t cur = epoch_and_active_.load(std::memory_order_acquire);
      if (cur == seen) {
        int spins = 0;
        while (cur == seen && spins < 16000) {
          ++spins;
          cpu_yield();
          cur = epoch_and_active_.load(std::memory_order_acquire);
        }
        if (cur == seen) {
          std::unique_lock<std::mutex> lk(sleep_mu_);
          sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
          sleep_cv_.wait(lk, [&]() {
            return epoch_and_active_.load(std::memory_order_seq_cst) != seen;
          });
          sleeping_count_.fetch_sub(1, std::memory_order_relaxed);
          cur = epoch_and_active_.load(std::memory_order_acquire);
        }
      }
      seen = cur;
      const uint64_t ep = cur >> 8;
      const uint32_t active = static_cast<uint32_t>(cur & 0xFFu);
      if (tid < active && try_claim(tid, ep)) {
        current_fn_(current_ctx_, tid);
        done_count_.fetch_add(1, std::memory_order_release);
      }
    }
  }
};

// Runtime ARM64 feature probes (zero-cost cached statics).
[[maybe_unused]] inline bool cpu_has_dotprod() {
#if !SYV10_USE_DOTPROD
  return false;
#elif !defined(SYV10_RUNTIME_DOTPROD)
  return true;
#elif defined(__APPLE__)
  static const bool has = []() {
    int v = 0;
    size_t sz = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, nullptr, 0) == 0 && v != 0;
  }();
  return has;
#elif defined(__linux__)
  static const bool has = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
  return has;
#else
  return false;
#endif
}

[[maybe_unused]] inline bool cpu_has_i8mm() {
#if !SYV10_USE_I8MM
  return false;
#elif !defined(SYV10_RUNTIME_I8MM)
  return true;
#elif defined(__APPLE__)
  static const bool has = []() {
    int v = 0;
    size_t sz = sizeof(v);
    return sysctlbyname("hw.optional.arm.FEAT_I8MM", &v, &sz, nullptr, 0) == 0 && v != 0;
  }();
  return has;
#elif defined(__linux__)
  static const bool has = (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
  return has;
#else
  return false;
#endif
}

// Prepared activation for QuEST linear projections (reused across Q/K/V and Gate/Up).
// On ARMv8.2+ dotprod CPUs, stores dual-byte W4A15 representation x ~= (q_hi + q_lo/128) * xs
// per group-32: 15-bit activation precision (< 5e-4 parity) at full vdotq_s32 throughput.
struct PreparedAct {
  const float* x_fp32 = nullptr;
#if SYV10_USE_DOTPROD
  const int8_t* q_hi = nullptr;
  const int8_t* q_lo = nullptr;
  const float* xs = nullptr;
#endif
  bool hadamard_applied = false;
};

inline void add_scaled_f16_vec(float* dst, const uint16_t* src_f16, float weight, uint32_t n) {
#if SYV10_USE_FP16_INTRIN
  const __fp16* sh = reinterpret_cast<const __fp16*>(src_f16);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    float16x8_t h8 = vld1q_f16(sh + i);
    vst1q_f32(dst + i, vfmaq_n_f32(vld1q_f32(dst + i), vcvt_f32_f16(vget_low_f16(h8)), weight));
    vst1q_f32(dst + i + 4,
              vfmaq_n_f32(vld1q_f32(dst + i + 4), vcvt_f32_f16(vget_high_f16(h8)), weight));
  }
  for (; i < n; ++i) dst[i] += weight * static_cast<float>(sh[i]);
#else
  for (uint32_t i = 0; i < n; ++i) dst[i] += weight * fp16_to_fp32(src_f16[i]);
#endif
}

#if SYV10_USE_DOTPROD
inline void quantize_x_g32_dual15(const float* x, uint32_t cols, int8_t* q_hi, int8_t* q_lo,
                                  float* xs) {
  const uint32_t ng = cols / 32;
  const int8x16_t vmin8 = vdupq_n_s8(-127);
  const int8x16_t vmax8 = vdupq_n_s8(127);
  for (uint32_t g = 0; g < ng; ++g) {
    const float* xg = x + g * 32;
    int8_t* qhg = q_hi + g * 32;
    int8_t* qlg = q_lo + g * 32;
    float32x4_t m0 = vmaxq_f32(vabsq_f32(vld1q_f32(xg + 0)), vabsq_f32(vld1q_f32(xg + 4)));
    float32x4_t m1 = vmaxq_f32(vabsq_f32(vld1q_f32(xg + 8)), vabsq_f32(vld1q_f32(xg + 12)));
    float32x4_t m2 = vmaxq_f32(vabsq_f32(vld1q_f32(xg + 16)), vabsq_f32(vld1q_f32(xg + 20)));
    float32x4_t m3 = vmaxq_f32(vabsq_f32(vld1q_f32(xg + 24)), vabsq_f32(vld1q_f32(xg + 28)));
    float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
    if (amax < 1e-8f) {
      xs[g] = 0.0f;
      vst1q_s8(qhg, vdupq_n_s8(0));
      vst1q_s8(qhg + 16, vdupq_n_s8(0));
      vst1q_s8(qlg, vdupq_n_s8(0));
      vst1q_s8(qlg + 16, vdupq_n_s8(0));
      continue;
    }
    const float s = amax / 127.0f;
    const float inv = 127.0f / amax;
    xs[g] = s;
    const float32x4_t vs = vdupq_n_f32(s);
    const float32x4_t vinv = vdupq_n_f32(inv);
    const float32x4_t vinv128 = vdupq_n_f32(inv * 128.0f);
    for (uint32_t j = 0; j < 32; j += 16) {
      float32x4_t x0 = vld1q_f32(xg + j + 0);
      float32x4_t x1 = vld1q_f32(xg + j + 4);
      float32x4_t x2 = vld1q_f32(xg + j + 8);
      float32x4_t x3 = vld1q_f32(xg + j + 12);
      int32x4_t h0 = vcvtnq_s32_f32(vmulq_f32(x0, vinv));
      int32x4_t h1 = vcvtnq_s32_f32(vmulq_f32(x1, vinv));
      int32x4_t h2 = vcvtnq_s32_f32(vmulq_f32(x2, vinv));
      int32x4_t h3 = vcvtnq_s32_f32(vmulq_f32(x3, vinv));
      int8x16_t qh = vminq_s8(
          vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(h0), vqmovn_s32(h1))),
                               vqmovn_s16(vcombine_s16(vqmovn_s32(h2), vqmovn_s32(h3)))),
                   vmin8),
          vmax8);
      vst1q_s8(qhg + j, qh);

      float32x4_t r0 = vfmsq_f32(x0, vcvtq_f32_s32(h0), vs);
      float32x4_t r1 = vfmsq_f32(x1, vcvtq_f32_s32(h1), vs);
      float32x4_t r2 = vfmsq_f32(x2, vcvtq_f32_s32(h2), vs);
      float32x4_t r3 = vfmsq_f32(x3, vcvtq_f32_s32(h3), vs);
      int32x4_t l0 = vcvtnq_s32_f32(vmulq_f32(r0, vinv128));
      int32x4_t l1 = vcvtnq_s32_f32(vmulq_f32(r1, vinv128));
      int32x4_t l2 = vcvtnq_s32_f32(vmulq_f32(r2, vinv128));
      int32x4_t l3 = vcvtnq_s32_f32(vmulq_f32(r3, vinv128));
      int8x16_t ql = vminq_s8(
          vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(l0), vqmovn_s32(l1))),
                               vqmovn_s16(vcombine_s16(vqmovn_s32(l2), vqmovn_s32(l3)))),
                   vmin8),
          vmax8);
      vst1q_s8(qlg + j, ql);
    }
  }
}

// Per-vector dual-byte 15-bit activation quantization for Q8_ROW LM head:
// x[i] ~= (q_hi[i] + q_lo[i]/128) * s_out. Zero per-group scale ops inside the inner cols loop!
inline float quantize_vec_dual15(const float* x, uint32_t cols, int8_t* q_hi, int8_t* q_lo) {
  float32x4_t m0 = vdupq_n_f32(0.0f);
  float32x4_t m1 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 8 <= cols; i += 8) {
    m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
    m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
  }
  float amax = vmaxvq_f32(vmaxq_f32(m0, m1));
  for (; i < cols; ++i) {
    float v = std::fabs(x[i]);
    if (v > amax) amax = v;
  }
  if (amax < 1e-8f) {
    std::memset(q_hi, 0, cols);
    std::memset(q_lo, 0, cols);
    return 0.0f;
  }
  const float s = amax / 127.0f;
  const float inv = 127.0f / amax;
  const float32x4_t vs = vdupq_n_f32(s);
  const float32x4_t vinv = vdupq_n_f32(inv);
  const float32x4_t vinv128 = vdupq_n_f32(inv * 128.0f);
  const int8x16_t vmin8 = vdupq_n_s8(-127);
  const int8x16_t vmax8 = vdupq_n_s8(127);
  uint32_t j = 0;
  for (; j + 16 <= cols; j += 16) {
    float32x4_t x0 = vld1q_f32(x + j + 0);
    float32x4_t x1 = vld1q_f32(x + j + 4);
    float32x4_t x2 = vld1q_f32(x + j + 8);
    float32x4_t x3 = vld1q_f32(x + j + 12);
    int32x4_t h0 = vcvtnq_s32_f32(vmulq_f32(x0, vinv));
    int32x4_t h1 = vcvtnq_s32_f32(vmulq_f32(x1, vinv));
    int32x4_t h2 = vcvtnq_s32_f32(vmulq_f32(x2, vinv));
    int32x4_t h3 = vcvtnq_s32_f32(vmulq_f32(x3, vinv));
    int8x16_t qh = vminq_s8(
        vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(h0), vqmovn_s32(h1))),
                             vqmovn_s16(vcombine_s16(vqmovn_s32(h2), vqmovn_s32(h3)))),
                 vmin8),
        vmax8);
    vst1q_s8(q_hi + j, qh);

    float32x4_t r0 = vfmsq_f32(x0, vcvtq_f32_s32(h0), vs);
    float32x4_t r1 = vfmsq_f32(x1, vcvtq_f32_s32(h1), vs);
    float32x4_t r2 = vfmsq_f32(x2, vcvtq_f32_s32(h2), vs);
    float32x4_t r3 = vfmsq_f32(x3, vcvtq_f32_s32(h3), vs);
    int32x4_t l0 = vcvtnq_s32_f32(vmulq_f32(r0, vinv128));
    int32x4_t l1 = vcvtnq_s32_f32(vmulq_f32(r1, vinv128));
    int32x4_t l2 = vcvtnq_s32_f32(vmulq_f32(r2, vinv128));
    int32x4_t l3 = vcvtnq_s32_f32(vmulq_f32(r3, vinv128));
    int8x16_t ql = vminq_s8(
        vmaxq_s8(vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(l0), vqmovn_s32(l1))),
                             vqmovn_s16(vcombine_s16(vqmovn_s32(l2), vqmovn_s32(l3)))),
                 vmin8),
        vmax8);
    vst1q_s8(q_lo + j, ql);
  }
  for (; j < cols; ++j) {
    int hi = std::clamp(static_cast<int>(std::lrintf(x[j] * inv)), -127, 127);
    int lo = std::clamp(static_cast<int>(std::lrintf((x[j] - static_cast<float>(hi) * s) * inv * 128.0f)),
                        -127, 127);
    q_hi[j] = static_cast<int8_t>(hi);
    q_lo[j] = static_cast<int8_t>(lo);
  }
  return s;
}

template <bool IsF32Scale>
inline float32x4_t load_4row_group_scales(const TensorView& tv, size_t sb0, size_t sb1, size_t sb2,
                                          size_t sb3, uint32_t g) {
  const float32x4_t vmin = vdupq_n_f32(1e-6f);
  if constexpr (IsF32Scale) {
    const float* sf = tv.scales_f32();
    float32x4_t v = vdupq_n_f32(sf[sb0 + g]);
    v = vsetq_lane_f32(sf[sb1 + g], v, 1);
    v = vsetq_lane_f32(sf[sb2 + g], v, 2);
    v = vsetq_lane_f32(sf[sb3 + g], v, 3);
    return vmaxq_f32(v, vmin);
  } else {
#if SYV10_USE_FP16_INTRIN
    const __fp16* sh = reinterpret_cast<const __fp16*>(tv.scales_f16());
    float16x4_t h4 = vdup_n_f16(sh[sb0 + g]);
    h4 = vset_lane_f16(sh[sb1 + g], h4, 1);
    h4 = vset_lane_f16(sh[sb2 + g], h4, 2);
    h4 = vset_lane_f16(sh[sb3 + g], h4, 3);
    return vmaxq_f32(vcvt_f32_f16(h4), vmin);
#else
    const uint16_t* sh = tv.scales_f16();
    float tmp[4] = {fp16_to_fp32(sh[sb0 + g]), fp16_to_fp32(sh[sb1 + g]),
                    fp16_to_fp32(sh[sb2 + g]), fp16_to_fp32(sh[sb3 + g])};
    return vmaxq_f32(vld1q_f32(tmp), vmin);
#endif
  }
}

// 4-row vectorized W4A15 SDOT kernel for T=1 matvec: zero GPR transfers, zero inner branches,
// 4x activation register reuse across 4 output rows.
template <bool IsF32Scale>
SYV10_DOTPROD_ATTR void dot_q4_g32_4rows_dp15(const uint8_t* w0, const uint8_t* w1,
                                              const uint8_t* w2, const uint8_t* w3,
                                              const TensorView& tv, size_t sb0, size_t sb1,
                                              size_t sb2, size_t sb3, const int8_t* qh,
                                              const int8_t* ql, const float* xs, uint32_t n_groups,
                                              float* out4) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);
  float32x4_t acc4 = vdupq_n_f32(0.0f);

  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t off = g * 32;
    const uint32_t woff = g * 16;
    int8x16_t qh_lo = vld1q_s8(qh + off);
    int8x16_t qh_hi = vld1q_s8(qh + off + 16);
    int8x16_t ql_lo = vld1q_s8(ql + off);
    int8x16_t ql_hi = vld1q_s8(ql + off + 16);

    uint8x16_t p0 = vld1q_u8(w0 + woff);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int32x4_t ah0 = vdotq_s32(vdotq_s32(zero, w0_lo, qh_lo), w0_hi, qh_hi);
    int32x4_t al0 = vdotq_s32(vdotq_s32(zero, w0_lo, ql_lo), w0_hi, ql_hi);

    uint8x16_t p1 = vld1q_u8(w1 + woff);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);
    int32x4_t ah1 = vdotq_s32(vdotq_s32(zero, w1_lo, qh_lo), w1_hi, qh_hi);
    int32x4_t al1 = vdotq_s32(vdotq_s32(zero, w1_lo, ql_lo), w1_hi, ql_hi);

    uint8x16_t p2 = vld1q_u8(w2 + woff);
    int8x16_t w2_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), bias8);
    int8x16_t w2_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), bias8);
    int32x4_t ah2 = vdotq_s32(vdotq_s32(zero, w2_lo, qh_lo), w2_hi, qh_hi);
    int32x4_t al2 = vdotq_s32(vdotq_s32(zero, w2_lo, ql_lo), w2_hi, ql_hi);

    uint8x16_t p3 = vld1q_u8(w3 + woff);
    int8x16_t w3_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), bias8);
    int8x16_t w3_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), bias8);
    int32x4_t ah3 = vdotq_s32(vdotq_s32(zero, w3_lo, qh_lo), w3_hi, qh_hi);
    int32x4_t al3 = vdotq_s32(vdotq_s32(zero, w3_lo, ql_lo), w3_hi, ql_hi);

    int32x4_t sh = vpaddq_s32(vpaddq_s32(ah0, ah1), vpaddq_s32(ah2, ah3));
    int32x4_t sl = vpaddq_s32(vpaddq_s32(al0, al1), vpaddq_s32(al2, al3));
    float32x4_t dot4 = vfmaq_n_f32(vcvtq_f32_s32(sh), vcvtq_f32_s32(sl), kInv128);
    float32x4_t ws4 = load_4row_group_scales<IsF32Scale>(tv, sb0, sb1, sb2, sb3, g);
    acc4 = vfmaq_f32(acc4, dot4, vmulq_n_f32(ws4, xs[g]));
  }
  vst1q_f32(out4, acc4);
}

SYV10_DOTPROD_ATTR float dot_q4_g32_1row_dp15(const uint8_t* w0, const TensorView& tv, size_t sb0,
                                              const int8_t* qh, const int8_t* ql, const float* xs,
                                              uint32_t n_groups) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);
  float sum0 = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t off = g * 32;
    uint8x16_t p0 = vld1q_u8(w0 + g * 16);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int32x4_t ah0 = vdotq_s32(vdotq_s32(zero, w0_lo, vld1q_s8(qh + off)), w0_hi,
                              vld1q_s8(qh + off + 16));
    int32x4_t al0 = vdotq_s32(vdotq_s32(zero, w0_lo, vld1q_s8(ql + off)), w0_hi,
                              vld1q_s8(ql + off + 16));
    sum0 += (static_cast<float>(vaddvq_s32(ah0)) + static_cast<float>(vaddvq_s32(al0)) * kInv128) *
            (read_group_scale(tv, sb0 + g) * xs[g]);
  }
  return sum0;
}

// Single-row Q8_ROW SDOT W8A15 dot product (used for sparse vocab scoring in Trie & Tier-3).
SYV10_DOTPROD_ATTR float dot_q8_row_dp15(const int8_t* w_row, float w_scale, const int8_t* qh,
                                         const int8_t* ql, float x_scale, uint32_t cols) {
  constexpr float kInv128 = 1.0f / 128.0f;
  int32x4_t ah0 = vdupq_n_s32(0), ah1 = vdupq_n_s32(0);
  int32x4_t al0 = vdupq_n_s32(0), al1 = vdupq_n_s32(0);
  uint32_t c = 0;
  for (; c + 32 <= cols; c += 32) {
    int8x16_t w0 = vld1q_s8(w_row + c);
    int8x16_t w1 = vld1q_s8(w_row + c + 16);
    ah0 = vdotq_s32(ah0, w0, vld1q_s8(qh + c));
    ah1 = vdotq_s32(ah1, w1, vld1q_s8(qh + c + 16));
    al0 = vdotq_s32(al0, w0, vld1q_s8(ql + c));
    al1 = vdotq_s32(al1, w1, vld1q_s8(ql + c + 16));
  }
  for (; c + 16 <= cols; c += 16) {
    int8x16_t w0 = vld1q_s8(w_row + c);
    ah0 = vdotq_s32(ah0, w0, vld1q_s8(qh + c));
    al0 = vdotq_s32(al0, w0, vld1q_s8(ql + c));
  }
  float dot = static_cast<float>(vaddvq_s32(vaddq_s32(ah0, ah1))) +
              static_cast<float>(vaddvq_s32(vaddq_s32(al0, al1))) * kInv128;
  for (; c < cols; ++c) {
    dot += static_cast<float>(w_row[c]) *
           (static_cast<float>(qh[c]) + static_cast<float>(ql[c]) * kInv128);
  }
  return dot * (w_scale * x_scale);
}

// 4-row x N-token (N in {2,3,4}) direct-register W4A15 SDOT microkernel:
// unpacks 4 Q4 rows in registers once per group, reuses them across N tokens AND reuses each
// token's qh/ql across all 4 rows, with contiguous vst1q_f32 output stores and zero stack unpack!
template <bool IsF32Scale, int NTok>
SYV10_DOTPROD_ATTR void dot_q4_4rows_ntoks_direct_dp15(const uint8_t* w0, const uint8_t* w1,
                                                       const uint8_t* w2, const uint8_t* w3,
                                                       const TensorView& tv, size_t sb0, size_t sb1,
                                                       size_t sb2, size_t sb3,
                                                       const PreparedAct* acts, float* const* outs,
                                                       uint32_t r, uint32_t n_groups) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);
  float32x4_t acc[NTok];
  for (int t = 0; t < NTok; ++t) acc[t] = vdupq_n_f32(0.0f);

  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t off = g * 32;
    const uint32_t woff = g * 16;
    uint8x16_t p0 = vld1q_u8(w0 + woff);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    uint8x16_t p1 = vld1q_u8(w1 + woff);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);
    uint8x16_t p2 = vld1q_u8(w2 + woff);
    int8x16_t w2_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), bias8);
    int8x16_t w2_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), bias8);
    uint8x16_t p3 = vld1q_u8(w3 + woff);
    int8x16_t w3_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), bias8);
    int8x16_t w3_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), bias8);
    float32x4_t ws4 = load_4row_group_scales<IsF32Scale>(tv, sb0, sb1, sb2, sb3, g);

    for (int t = 0; t < NTok; ++t) {
      int8x16_t qh_lo = vld1q_s8(acts[t].q_hi + off);
      int8x16_t qh_hi = vld1q_s8(acts[t].q_hi + off + 16);
      int32x4_t ah0 = vdotq_s32(vdotq_s32(zero, w0_lo, qh_lo), w0_hi, qh_hi);
      int32x4_t ah1 = vdotq_s32(vdotq_s32(zero, w1_lo, qh_lo), w1_hi, qh_hi);
      int32x4_t ah2 = vdotq_s32(vdotq_s32(zero, w2_lo, qh_lo), w2_hi, qh_hi);
      int32x4_t ah3 = vdotq_s32(vdotq_s32(zero, w3_lo, qh_lo), w3_hi, qh_hi);
      int32x4_t sh = vpaddq_s32(vpaddq_s32(ah0, ah1), vpaddq_s32(ah2, ah3));

      int8x16_t ql_lo = vld1q_s8(acts[t].q_lo + off);
      int8x16_t ql_hi = vld1q_s8(acts[t].q_lo + off + 16);
      int32x4_t al0 = vdotq_s32(vdotq_s32(zero, w0_lo, ql_lo), w0_hi, ql_hi);
      int32x4_t al1 = vdotq_s32(vdotq_s32(zero, w1_lo, ql_lo), w1_hi, ql_hi);
      int32x4_t al2 = vdotq_s32(vdotq_s32(zero, w2_lo, ql_lo), w2_hi, ql_hi);
      int32x4_t al3 = vdotq_s32(vdotq_s32(zero, w3_lo, ql_lo), w3_hi, ql_hi);
      int32x4_t sl = vpaddq_s32(vpaddq_s32(al0, al1), vpaddq_s32(al2, al3));

      float32x4_t dot4 = vfmaq_n_f32(vcvtq_f32_s32(sh), vcvtq_f32_s32(sl), kInv128);
      acc[t] = vfmaq_f32(acc[t], dot4, vmulq_n_f32(ws4, acts[t].xs[g]));
    }
  }
  for (int t = 0; t < NTok; ++t) vst1q_f32(outs[t] + r, acc[t]);
}

// 4-row x N-token microkernel reading L1-unpacked 4-row interleaved weights (used when count > 4).
template <int NTok>
SYV10_DOTPROD_ATTR void dot_q4_4rows_unpacked_ntoks_dp15(const int8_t* w4_u, const float* ws4_u,
                                                         const PreparedAct* acts,
                                                         float* const* outs, uint32_t r,
                                                         uint32_t n_groups) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const int32x4_t zero = vdupq_n_s32(0);
  float32x4_t acc[NTok];
  for (int t = 0; t < NTok; ++t) acc[t] = vdupq_n_f32(0.0f);

  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t off = g * 32;
    const int8_t* wg = w4_u + static_cast<size_t>(g) * 128;
    int8x16_t w0_lo = vld1q_s8(wg + 0);
    int8x16_t w0_hi = vld1q_s8(wg + 16);
    int8x16_t w1_lo = vld1q_s8(wg + 32);
    int8x16_t w1_hi = vld1q_s8(wg + 48);
    int8x16_t w2_lo = vld1q_s8(wg + 64);
    int8x16_t w2_hi = vld1q_s8(wg + 80);
    int8x16_t w3_lo = vld1q_s8(wg + 96);
    int8x16_t w3_hi = vld1q_s8(wg + 112);
    float32x4_t ws4 = vld1q_f32(ws4_u + g * 4);

    for (int t = 0; t < NTok; ++t) {
      int8x16_t qh_lo = vld1q_s8(acts[t].q_hi + off);
      int8x16_t qh_hi = vld1q_s8(acts[t].q_hi + off + 16);
      int32x4_t ah0 = vdotq_s32(vdotq_s32(zero, w0_lo, qh_lo), w0_hi, qh_hi);
      int32x4_t ah1 = vdotq_s32(vdotq_s32(zero, w1_lo, qh_lo), w1_hi, qh_hi);
      int32x4_t ah2 = vdotq_s32(vdotq_s32(zero, w2_lo, qh_lo), w2_hi, qh_hi);
      int32x4_t ah3 = vdotq_s32(vdotq_s32(zero, w3_lo, qh_lo), w3_hi, qh_hi);
      int32x4_t sh = vpaddq_s32(vpaddq_s32(ah0, ah1), vpaddq_s32(ah2, ah3));

      int8x16_t ql_lo = vld1q_s8(acts[t].q_lo + off);
      int8x16_t ql_hi = vld1q_s8(acts[t].q_lo + off + 16);
      int32x4_t al0 = vdotq_s32(vdotq_s32(zero, w0_lo, ql_lo), w0_hi, ql_hi);
      int32x4_t al1 = vdotq_s32(vdotq_s32(zero, w1_lo, ql_lo), w1_hi, ql_hi);
      int32x4_t al2 = vdotq_s32(vdotq_s32(zero, w2_lo, ql_lo), w2_hi, ql_hi);
      int32x4_t al3 = vdotq_s32(vdotq_s32(zero, w3_lo, ql_lo), w3_hi, ql_hi);
      int32x4_t sl = vpaddq_s32(vpaddq_s32(al0, al1), vpaddq_s32(al2, al3));

      float32x4_t dot4 = vfmaq_n_f32(vcvtq_f32_s32(sh), vcvtq_f32_s32(sl), kInv128);
      acc[t] = vfmaq_f32(acc[t], dot4, vmulq_n_f32(ws4, acts[t].xs[g]));
    }
  }
  for (int t = 0; t < NTok; ++t) vst1q_f32(outs[t] + r, acc[t]);
}

#if SYV10_USE_I8MM
// Pack pairs of W4A15 dual-byte activations into 2x8 interleaved tiles for ARMv8.6-A vmmlaq_s32.
struct PackedI8mmActs {
  const int8_t* xh_pack = nullptr;  // [n_pairs * 2 * cols]
  const int8_t* xl_pack = nullptr;  // [n_pairs * 2 * cols]
  const float* xs_pair = nullptr;   // [n_pairs * ng * 2]
  uint32_t cols = 0;
  size_t count = 0;
};

inline void pack_acts_i8mm_dp15(const PreparedAct* acts, size_t count, uint32_t cols,
                                std::vector<int8_t>& xh_buf, std::vector<int8_t>& xl_buf,
                                std::vector<float>& xs_buf, PackedI8mmActs& out) {
  const size_t n_pairs = count / 2;
  const uint32_t ng = cols / 32;
  xh_buf.resize(n_pairs * 2 * cols);
  xl_buf.resize(n_pairs * 2 * cols);
  xs_buf.resize(n_pairs * ng * 2);
  for (size_t p = 0; p < n_pairs; ++p) {
    const PreparedAct& a0 = acts[2 * p];
    const PreparedAct& a1 = acts[2 * p + 1];
    int8_t* dh = xh_buf.data() + p * 2 * cols;
    int8_t* dl = xl_buf.data() + p * 2 * cols;
    float* ds = xs_buf.data() + p * ng * 2;
    for (uint32_t g = 0; g < ng; ++g) {
      const uint32_t off = g * 32;
      int8_t* gh = dh + static_cast<size_t>(g) * 64;
      int8_t* gl = dl + static_cast<size_t>(g) * 64;
      int8x16_t h0_lo = vld1q_s8(a0.q_hi + off);
      int8x16_t h0_hi = vld1q_s8(a0.q_hi + off + 16);
      int8x16_t h1_lo = vld1q_s8(a1.q_hi + off);
      int8x16_t h1_hi = vld1q_s8(a1.q_hi + off + 16);
      vst1q_s8(gh + 0, vcombine_s8(vget_low_s8(h0_lo), vget_low_s8(h1_lo)));
      vst1q_s8(gh + 16, vcombine_s8(vget_high_s8(h0_lo), vget_high_s8(h1_lo)));
      vst1q_s8(gh + 32, vcombine_s8(vget_low_s8(h0_hi), vget_low_s8(h1_hi)));
      vst1q_s8(gh + 48, vcombine_s8(vget_high_s8(h0_hi), vget_high_s8(h1_hi)));

      int8x16_t l0_lo = vld1q_s8(a0.q_lo + off);
      int8x16_t l0_hi = vld1q_s8(a0.q_lo + off + 16);
      int8x16_t l1_lo = vld1q_s8(a1.q_lo + off);
      int8x16_t l1_hi = vld1q_s8(a1.q_lo + off + 16);
      vst1q_s8(gl + 0, vcombine_s8(vget_low_s8(l0_lo), vget_low_s8(l1_lo)));
      vst1q_s8(gl + 16, vcombine_s8(vget_high_s8(l0_lo), vget_high_s8(l1_lo)));
      vst1q_s8(gl + 32, vcombine_s8(vget_low_s8(l0_hi), vget_low_s8(l1_hi)));
      vst1q_s8(gl + 48, vcombine_s8(vget_high_s8(l0_hi), vget_high_s8(l1_hi)));

      ds[g * 2 + 0] = a0.xs[g];
      ds[g * 2 + 1] = a1.xs[g];
    }
  }
  out.xh_pack = xh_buf.data();
  out.xl_pack = xl_buf.data();
  out.xs_pair = xs_buf.data();
  out.cols = cols;
  out.count = count;
}

// ARMv8.6-A I8MM (vmmlaq_s32) 2-row x 4-token W4A15 GEMM range kernel.
// Produces bit-identical int32 group dot products to vdotq_s32 W4A15 (0.0 accuracy drift).
template <bool IsF32Scale>
SYV10_I8MM_ATTR void gemm_q4_i8mm_range_dp15(const TensorView& tv, const PackedI8mmActs& pa,
                                             const PreparedAct* acts, float* const* outs,
                                             uint32_t r_begin, uint32_t r_end) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const uint32_t C = tv.cols;
  const uint32_t ng = C / 32;
  const size_t row_bytes = C / 2;
  const size_t n_pairs = pa.count / 2;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);

  int8_t w2_stack[2 * 2048];
  float32x4_t ws_stack[64];
  std::vector<int8_t> w2_heap;
  std::vector<float32x4_t> ws_heap;
  int8_t* w2_pack = w2_stack;
  float32x4_t* ws_pair = ws_stack;
  if (static_cast<size_t>(C) * 2 > sizeof(w2_stack)) {
    w2_heap.resize(static_cast<size_t>(C) * 2);
    w2_pack = w2_heap.data();
  }
  if (ng > 64) {
    ws_heap.resize(ng);
    ws_pair = ws_heap.data();
  }

  auto load_scale = [&](size_t idx) -> float {
    float s = IsF32Scale ? tv.scales_f32()[idx] : fp16_to_fp32(tv.scales_f16()[idx]);
    return (s < 1e-6f) ? 1e-6f : s;
  };

  uint32_t r = r_begin;
  for (; r + 1 < r_end; r += 2) {
    if (r + 6 < r_end) {
      __builtin_prefetch(tv.data + static_cast<size_t>(r + 6) * row_bytes, 0, 1);
    }
    const uint8_t* w0 = tv.data + static_cast<size_t>(r) * row_bytes;
    const uint8_t* w1 = w0 + row_bytes;
    const size_t sb0 = static_cast<size_t>(r) * ng;
    const size_t sb1 = sb0 + ng;

    for (uint32_t g = 0; g < ng; ++g) {
      uint8x16_t p0 = vld1q_u8(w0 + g * 16);
      uint8x16_t p1 = vld1q_u8(w1 + g * 16);
      int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
      int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
      int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
      int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);
      int8_t* wp = w2_pack + static_cast<size_t>(g) * 64;
      vst1q_s8(wp + 0, vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo)));
      vst1q_s8(wp + 16, vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo)));
      vst1q_s8(wp + 32, vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi)));
      vst1q_s8(wp + 48, vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi)));
      ws_pair[g] = vcombine_f32(vdup_n_f32(load_scale(sb0 + g)), vdup_n_f32(load_scale(sb1 + g)));
    }

    size_t p = 0;
    for (; p + 1 < n_pairs; p += 2) {
      const int8_t* xh0_base = pa.xh_pack + p * 2 * C;
      const int8_t* xh1_base = xh0_base + static_cast<size_t>(2) * C;
      const int8_t* xl0_base = pa.xl_pack + p * 2 * C;
      const int8_t* xl1_base = xl0_base + static_cast<size_t>(2) * C;
      const float* xs0 = pa.xs_pair + p * ng * 2;
      const float* xs1 = xs0 + ng * 2;
      float32x4_t f01 = vdupq_n_f32(0.0f);
      float32x4_t f23 = vdupq_n_f32(0.0f);
      for (uint32_t g = 0; g < ng; ++g) {
        const int8_t* wp = w2_pack + static_cast<size_t>(g) * 64;
        const int8_t* xh0 = xh0_base + static_cast<size_t>(g) * 64;
        const int8_t* xh1 = xh1_base + static_cast<size_t>(g) * 64;
        const int8_t* xl0 = xl0_base + static_cast<size_t>(g) * 64;
        const int8_t* xl1 = xl1_base + static_cast<size_t>(g) * 64;
        int8x16_t W0 = vld1q_s8(wp + 0);
        int8x16_t W1 = vld1q_s8(wp + 16);
        int8x16_t W2 = vld1q_s8(wp + 32);
        int8x16_t W3 = vld1q_s8(wp + 48);

        int32x4_t ah01 = vdupq_n_s32(0), ah23 = vdupq_n_s32(0);
        int32x4_t al01 = vdupq_n_s32(0), al23 = vdupq_n_s32(0);
        ah01 = vmmlaq_s32(ah01, W0, vld1q_s8(xh0 + 0));
        ah23 = vmmlaq_s32(ah23, W0, vld1q_s8(xh1 + 0));
        al01 = vmmlaq_s32(al01, W0, vld1q_s8(xl0 + 0));
        al23 = vmmlaq_s32(al23, W0, vld1q_s8(xl1 + 0));

        ah01 = vmmlaq_s32(ah01, W1, vld1q_s8(xh0 + 16));
        ah23 = vmmlaq_s32(ah23, W1, vld1q_s8(xh1 + 16));
        al01 = vmmlaq_s32(al01, W1, vld1q_s8(xl0 + 16));
        al23 = vmmlaq_s32(al23, W1, vld1q_s8(xl1 + 16));

        ah01 = vmmlaq_s32(ah01, W2, vld1q_s8(xh0 + 32));
        ah23 = vmmlaq_s32(ah23, W2, vld1q_s8(xh1 + 32));
        al01 = vmmlaq_s32(al01, W2, vld1q_s8(xl0 + 32));
        al23 = vmmlaq_s32(al23, W2, vld1q_s8(xl1 + 32));

        ah01 = vmmlaq_s32(ah01, W3, vld1q_s8(xh0 + 48));
        ah23 = vmmlaq_s32(ah23, W3, vld1q_s8(xh1 + 48));
        al01 = vmmlaq_s32(al01, W3, vld1q_s8(xl0 + 48));
        al23 = vmmlaq_s32(al23, W3, vld1q_s8(xl1 + 48));

        float32x4_t d01 = vfmaq_n_f32(vcvtq_f32_s32(ah01), vcvtq_f32_s32(al01), kInv128);
        float32x4_t d23 = vfmaq_n_f32(vcvtq_f32_s32(ah23), vcvtq_f32_s32(al23), kInv128);
        float32x2_t s01 = vld1_f32(xs0 + g * 2);
        float32x2_t s23 = vld1_f32(xs1 + g * 2);
        f01 = vfmaq_f32(f01, d01, vmulq_f32(ws_pair[g], vcombine_f32(s01, s01)));
        f23 = vfmaq_f32(f23, d23, vmulq_f32(ws_pair[g], vcombine_f32(s23, s23)));
      }
      const size_t b0 = 2 * p;
      outs[b0 + 0][r + 0] = vgetq_lane_f32(f01, 0);
      outs[b0 + 1][r + 0] = vgetq_lane_f32(f01, 1);
      outs[b0 + 0][r + 1] = vgetq_lane_f32(f01, 2);
      outs[b0 + 1][r + 1] = vgetq_lane_f32(f01, 3);
      outs[b0 + 2][r + 0] = vgetq_lane_f32(f23, 0);
      outs[b0 + 3][r + 0] = vgetq_lane_f32(f23, 1);
      outs[b0 + 2][r + 1] = vgetq_lane_f32(f23, 2);
      outs[b0 + 3][r + 1] = vgetq_lane_f32(f23, 3);
    }
    for (; p < n_pairs; ++p) {
      const int8_t* xh0_base = pa.xh_pack + p * 2 * C;
      const int8_t* xl0_base = pa.xl_pack + p * 2 * C;
      const float* xs0 = pa.xs_pair + p * ng * 2;
      float32x4_t f01 = vdupq_n_f32(0.0f);
      for (uint32_t g = 0; g < ng; ++g) {
        const int8_t* wp = w2_pack + static_cast<size_t>(g) * 64;
        const int8_t* xh0 = xh0_base + static_cast<size_t>(g) * 64;
        const int8_t* xl0 = xl0_base + static_cast<size_t>(g) * 64;
        int8x16_t W0 = vld1q_s8(wp + 0);
        int8x16_t W1 = vld1q_s8(wp + 16);
        int8x16_t W2 = vld1q_s8(wp + 32);
        int8x16_t W3 = vld1q_s8(wp + 48);
        int32x4_t ah01 = vdupq_n_s32(0), al01 = vdupq_n_s32(0);
        ah01 = vmmlaq_s32(ah01, W0, vld1q_s8(xh0 + 0));
        al01 = vmmlaq_s32(al01, W0, vld1q_s8(xl0 + 0));
        ah01 = vmmlaq_s32(ah01, W1, vld1q_s8(xh0 + 16));
        al01 = vmmlaq_s32(al01, W1, vld1q_s8(xl0 + 16));
        ah01 = vmmlaq_s32(ah01, W2, vld1q_s8(xh0 + 32));
        al01 = vmmlaq_s32(al01, W2, vld1q_s8(xl0 + 32));
        ah01 = vmmlaq_s32(ah01, W3, vld1q_s8(xh0 + 48));
        al01 = vmmlaq_s32(al01, W3, vld1q_s8(xl0 + 48));
        float32x4_t d01 = vfmaq_n_f32(vcvtq_f32_s32(ah01), vcvtq_f32_s32(al01), kInv128);
        float32x2_t s01 = vld1_f32(xs0 + g * 2);
        f01 = vfmaq_f32(f01, d01, vmulq_f32(ws_pair[g], vcombine_f32(s01, s01)));
      }
      const size_t b0 = 2 * p;
      outs[b0 + 0][r + 0] = vgetq_lane_f32(f01, 0);
      outs[b0 + 1][r + 0] = vgetq_lane_f32(f01, 1);
      outs[b0 + 0][r + 1] = vgetq_lane_f32(f01, 2);
      outs[b0 + 1][r + 1] = vgetq_lane_f32(f01, 3);
    }
  }
  for (; r < r_end; ++r) {
    const uint8_t* wr = tv.data + static_cast<size_t>(r) * row_bytes;
    const size_t sb = static_cast<size_t>(r) * ng;
    for (size_t b = 0; b < 2 * n_pairs; ++b) {
      outs[b][r] = dot_q4_g32_1row_dp15(wr, tv, sb, acts[b].q_hi, acts[b].q_lo, acts[b].xs, ng);
    }
  }
  if ((pa.count & 1u) != 0) {
    const size_t b = pa.count - 1;
    uint32_t rr = r_begin;
    for (; rr + 3 < r_end; rr += 4) {
      dot_q4_g32_4rows_dp15<IsF32Scale>(
          tv.data + static_cast<size_t>(rr + 0) * row_bytes,
          tv.data + static_cast<size_t>(rr + 1) * row_bytes,
          tv.data + static_cast<size_t>(rr + 2) * row_bytes,
          tv.data + static_cast<size_t>(rr + 3) * row_bytes, tv,
          static_cast<size_t>(rr + 0) * ng, static_cast<size_t>(rr + 1) * ng,
          static_cast<size_t>(rr + 2) * ng, static_cast<size_t>(rr + 3) * ng, acts[b].q_hi,
          acts[b].q_lo, acts[b].xs, ng, outs[b] + rr);
    }
    for (; rr < r_end; ++rr) {
      outs[b][rr] = dot_q4_g32_1row_dp15(tv.data + static_cast<size_t>(rr) * row_bytes, tv,
                                         static_cast<size_t>(rr) * ng, acts[b].q_hi, acts[b].q_lo,
                                         acts[b].xs, ng);
    }
  }
}
#endif

// 4-row NEON SDOT Q8_ROW LM head kernel: zero FP ops in inner cols loop!
SYV10_DOTPROD_ATTR void lm_head_q8_row_4rows_dp15(const int8_t* w_base, const float* w_scales,
                                                  uint32_t cols, uint32_t r_begin, uint32_t r_end,
                                                  const int8_t* qh, const int8_t* ql,
                                                  float x_scale, float bias, float* out) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const float32x4_t vbias = vdupq_n_f32(bias);
  uint32_t r = r_begin;
  for (; r + 3 < r_end; r += 4) {
    if (r + 8 < r_end) {
      __builtin_prefetch(w_base + static_cast<size_t>(r + 8) * cols, 0, 1);
    }
    const int8_t* w0 = w_base + static_cast<size_t>(r + 0) * cols;
    const int8_t* w1 = w_base + static_cast<size_t>(r + 1) * cols;
    const int8_t* w2 = w_base + static_cast<size_t>(r + 2) * cols;
    const int8_t* w3 = w_base + static_cast<size_t>(r + 3) * cols;
    int32x4_t ah0 = vdupq_n_s32(0), ah1 = vdupq_n_s32(0), ah2 = vdupq_n_s32(0), ah3 = vdupq_n_s32(0);
    int32x4_t al0 = vdupq_n_s32(0), al1 = vdupq_n_s32(0), al2 = vdupq_n_s32(0), al3 = vdupq_n_s32(0);
    uint32_t c = 0;
    for (; c + 32 <= cols; c += 32) {
      int8x16_t qh0 = vld1q_s8(qh + c);
      int8x16_t qh1 = vld1q_s8(qh + c + 16);
      int8x16_t ql0 = vld1q_s8(ql + c);
      int8x16_t ql1 = vld1q_s8(ql + c + 16);

      int8x16_t a0 = vld1q_s8(w0 + c);
      int8x16_t a1 = vld1q_s8(w0 + c + 16);
      ah0 = vdotq_s32(vdotq_s32(ah0, a0, qh0), a1, qh1);
      al0 = vdotq_s32(vdotq_s32(al0, a0, ql0), a1, ql1);

      int8x16_t b0 = vld1q_s8(w1 + c);
      int8x16_t b1 = vld1q_s8(w1 + c + 16);
      ah1 = vdotq_s32(vdotq_s32(ah1, b0, qh0), b1, qh1);
      al1 = vdotq_s32(vdotq_s32(al1, b0, ql0), b1, ql1);

      int8x16_t c0 = vld1q_s8(w2 + c);
      int8x16_t c1 = vld1q_s8(w2 + c + 16);
      ah2 = vdotq_s32(vdotq_s32(ah2, c0, qh0), c1, qh1);
      al2 = vdotq_s32(vdotq_s32(al2, c0, ql0), c1, ql1);

      int8x16_t d0 = vld1q_s8(w3 + c);
      int8x16_t d1 = vld1q_s8(w3 + c + 16);
      ah3 = vdotq_s32(vdotq_s32(ah3, d0, qh0), d1, qh1);
      al3 = vdotq_s32(vdotq_s32(al3, d0, ql0), d1, ql1);
    }
    int32x4_t sh = vpaddq_s32(vpaddq_s32(ah0, ah1), vpaddq_s32(ah2, ah3));
    int32x4_t sl = vpaddq_s32(vpaddq_s32(al0, al1), vpaddq_s32(al2, al3));
    float32x4_t dot4 = vfmaq_n_f32(vcvtq_f32_s32(sh), vcvtq_f32_s32(sl), kInv128);
    float32x4_t sc4 = vmulq_n_f32(vld1q_f32(w_scales + r), x_scale);
    vst1q_f32(out + r, vfmaq_f32(vbias, dot4, sc4));
  }
  for (; r < r_end; ++r) {
    out[r] = dot_q8_row_dp15(w_base + static_cast<size_t>(r) * cols, w_scales[r], qh, ql, x_scale,
                             cols) +
             bias;
  }
}

// Batched multi-beam Q8_ROW LM head (2..8 beams share ONE streaming pass over embed_tokens!).
SYV10_DOTPROD_ATTR void lm_head_q8_row_batch_dp15(const int8_t* w_base, const float* w_scales,
                                                  uint32_t cols, uint32_t r_begin, uint32_t r_end,
                                                  const int8_t* const* qh_list,
                                                  const int8_t* const* ql_list,
                                                  const float* x_scales, size_t n_beams, float bias,
                                                  float* const* outs) {
  constexpr float kInv128 = 1.0f / 128.0f;
  const float32x4_t vbias = vdupq_n_f32(bias);
  uint32_t r = r_begin;
  for (; r + 3 < r_end; r += 4) {
    if (r + 8 < r_end) {
      __builtin_prefetch(w_base + static_cast<size_t>(r + 8) * cols, 0, 1);
    }
    const int8_t* w0 = w_base + static_cast<size_t>(r + 0) * cols;
    const int8_t* w1 = w_base + static_cast<size_t>(r + 1) * cols;
    const int8_t* w2 = w_base + static_cast<size_t>(r + 2) * cols;
    const int8_t* w3 = w_base + static_cast<size_t>(r + 3) * cols;
    int32x4_t ah[8][4];
    int32x4_t al[8][4];
    for (size_t b = 0; b < n_beams; ++b) {
      for (int k = 0; k < 4; ++k) {
        ah[b][k] = vdupq_n_s32(0);
        al[b][k] = vdupq_n_s32(0);
      }
    }
    for (uint32_t c = 0; c + 32 <= cols; c += 32) {
      int8x16_t a0 = vld1q_s8(w0 + c), a1 = vld1q_s8(w0 + c + 16);
      int8x16_t b0 = vld1q_s8(w1 + c), b1 = vld1q_s8(w1 + c + 16);
      int8x16_t c0 = vld1q_s8(w2 + c), c1 = vld1q_s8(w2 + c + 16);
      int8x16_t d0 = vld1q_s8(w3 + c), d1 = vld1q_s8(w3 + c + 16);
      for (size_t b = 0; b < n_beams; ++b) {
        int8x16_t qh0 = vld1q_s8(qh_list[b] + c);
        int8x16_t qh1 = vld1q_s8(qh_list[b] + c + 16);
        int8x16_t ql0 = vld1q_s8(ql_list[b] + c);
        int8x16_t ql1 = vld1q_s8(ql_list[b] + c + 16);
        ah[b][0] = vdotq_s32(vdotq_s32(ah[b][0], a0, qh0), a1, qh1);
        al[b][0] = vdotq_s32(vdotq_s32(al[b][0], a0, ql0), a1, ql1);
        ah[b][1] = vdotq_s32(vdotq_s32(ah[b][1], b0, qh0), b1, qh1);
        al[b][1] = vdotq_s32(vdotq_s32(al[b][1], b0, ql0), b1, ql1);
        ah[b][2] = vdotq_s32(vdotq_s32(ah[b][2], c0, qh0), c1, qh1);
        al[b][2] = vdotq_s32(vdotq_s32(al[b][2], c0, ql0), c1, ql1);
        ah[b][3] = vdotq_s32(vdotq_s32(ah[b][3], d0, qh0), d1, qh1);
        al[b][3] = vdotq_s32(vdotq_s32(al[b][3], d0, ql0), d1, ql1);
      }
    }
    float32x4_t ws4 = vld1q_f32(w_scales + r);
    for (size_t b = 0; b < n_beams; ++b) {
      int32x4_t sh = vpaddq_s32(vpaddq_s32(ah[b][0], ah[b][1]), vpaddq_s32(ah[b][2], ah[b][3]));
      int32x4_t sl = vpaddq_s32(vpaddq_s32(al[b][0], al[b][1]), vpaddq_s32(al[b][2], al[b][3]));
      float32x4_t dot4 = vfmaq_n_f32(vcvtq_f32_s32(sh), vcvtq_f32_s32(sl), kInv128);
      vst1q_f32(outs[b] + r, vfmaq_f32(vbias, dot4, vmulq_n_f32(ws4, x_scales[b])));
    }
  }
  for (; r < r_end; ++r) {
    const int8_t* wr = w_base + static_cast<size_t>(r) * cols;
    for (size_t b = 0; b < n_beams; ++b) {
      outs[b][r] = dot_q8_row_dp15(wr, w_scales[r], qh_list[b], ql_list[b], x_scales[b], cols) +
                   bias;
    }
  }
}
#endif

#if SYV10_USE_FP16_INTRIN
inline void lm_head_f16_4rows(const uint16_t* w_base, uint32_t cols, uint32_t r_begin,
                              uint32_t r_end, const float* x, float bias, float* out) {
  const __fp16* wh_base = reinterpret_cast<const __fp16*>(w_base);
  const float32x4_t vbias = vdupq_n_f32(bias);
  uint32_t r = r_begin;
  for (; r + 3 < r_end; r += 4) {
    const __fp16* w0 = wh_base + static_cast<size_t>(r + 0) * cols;
    const __fp16* w1 = wh_base + static_cast<size_t>(r + 1) * cols;
    const __fp16* w2 = wh_base + static_cast<size_t>(r + 2) * cols;
    const __fp16* w3 = wh_base + static_cast<size_t>(r + 3) * cols;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (uint32_t c = 0; c + 8 <= cols; c += 8) {
      float32x4_t x0 = vld1q_f32(x + c);
      float32x4_t x1 = vld1q_f32(x + c + 4);
      float16x8_t h0 = vld1q_f16(w0 + c);
      a0 = vfmaq_f32(vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)), x0),
                     vcvt_f32_f16(vget_high_f16(h0)), x1);
      float16x8_t h1 = vld1q_f16(w1 + c);
      a1 = vfmaq_f32(vfmaq_f32(a1, vcvt_f32_f16(vget_low_f16(h1)), x0),
                     vcvt_f32_f16(vget_high_f16(h1)), x1);
      float16x8_t h2 = vld1q_f16(w2 + c);
      a2 = vfmaq_f32(vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h2)), x0),
                     vcvt_f32_f16(vget_high_f16(h2)), x1);
      float16x8_t h3 = vld1q_f16(w3 + c);
      a3 = vfmaq_f32(vfmaq_f32(a3, vcvt_f32_f16(vget_low_f16(h3)), x0),
                     vcvt_f32_f16(vget_high_f16(h3)), x1);
    }
    float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
    vst1q_f32(out + r, vaddq_f32(s4, vbias));
  }
  for (; r < r_end; ++r) {
    out[r] = dot_f16_row(w_base + static_cast<size_t>(r) * cols, x, cols) + bias;
  }
}
#endif

void matvec_linear_prepared(const TensorView& tv, const PreparedAct& act, float* out,
                            uint32_t max_threads = 1) {
  const uint32_t R = tv.rows;
  const uint32_t C = tv.cols;
  const uint64_t work = static_cast<uint64_t>(R) * C;
  // Gate T=1 Q4/Q3 thread dispatch at 1M weights so small/medium T=1 projections stay
  // barrier-free on the calling thread while large LM heads scale across cores.
  const uint32_t eff_threads = (work >= 1048576ULL && R >= 512) ? max_threads : 1u;
  const bool use_dp = cpu_has_dotprod();

  auto run_range = [&](uint32_t r_begin, uint32_t r_end) {
    switch (tv.dtype) {
      case kDTypeQ4G32: {
        const uint32_t ng = C / 32;
        const size_t row_bytes = C / 2;
#if SYV10_USE_DOTPROD
        if (use_dp && act.q_hi && act.q_lo && act.xs) {
          auto run_q4_dp = [&]<bool IsF32Scale>() {
            uint32_t r = r_begin;
            for (; r + 3 < r_end; r += 4) {
              if (r + 8 < r_end) {
                __builtin_prefetch(tv.data + static_cast<size_t>(r + 8) * row_bytes, 0, 1);
              }
              dot_q4_g32_4rows_dp15<IsF32Scale>(
                  tv.data + static_cast<size_t>(r + 0) * row_bytes,
                  tv.data + static_cast<size_t>(r + 1) * row_bytes,
                  tv.data + static_cast<size_t>(r + 2) * row_bytes,
                  tv.data + static_cast<size_t>(r + 3) * row_bytes, tv,
                  static_cast<size_t>(r + 0) * ng, static_cast<size_t>(r + 1) * ng,
                  static_cast<size_t>(r + 2) * ng, static_cast<size_t>(r + 3) * ng, act.q_hi,
                  act.q_lo, act.xs, ng, out + r);
            }
            for (; r < r_end; ++r) {
              out[r] = dot_q4_g32_1row_dp15(tv.data + static_cast<size_t>(r) * row_bytes, tv,
                                            static_cast<size_t>(r) * ng, act.q_hi, act.q_lo,
                                            act.xs, ng);
            }
          };
          if (tv.fp32_scales()) {
            run_q4_dp.template operator()<true>();
          } else {
            run_q4_dp.template operator()<false>();
          }
          return;
        }
#endif
        (void)use_dp;
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_q4_g32_row(tv.data + static_cast<size_t>(r) * row_bytes, tv,
                                  static_cast<size_t>(r) * ng, act.x_fp32, ng);
        }
        return;
      }
      case kDTypeQ3G32: {
        const uint32_t ng = C / 32;
        const size_t row_bytes = static_cast<size_t>(ng) * 12;
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_q3_g32_row(tv.data + static_cast<size_t>(r) * row_bytes, tv,
                                  static_cast<size_t>(r) * ng, act.x_fp32, ng);
        }
        return;
      }
      case kDTypeF16:
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_f16_row(tv.f16() + static_cast<size_t>(r) * C, act.x_fp32, C);
        }
        return;
      case kDTypeF32:
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_fp32(tv.f32() + static_cast<size_t>(r) * C, act.x_fp32, C);
        }
        return;
      case kDTypeQ8Row:
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_q8_row_fp32(tv.i8() + static_cast<size_t>(r) * C, tv.scales_f32()[r],
                                   act.x_fp32, C);
        }
        return;
      case kDTypeQ8G32: {
        const uint32_t ng = C / 32;
        for (uint32_t r = r_begin; r < r_end; ++r) {
          out[r] = dot_q8_g32_row_fp32(tv.i8() + static_cast<size_t>(r) * C, tv,
                                       static_cast<size_t>(r) * ng, act.x_fp32, ng);
        }
        return;
      }
    }
  };
  Syv10ThreadPool::instance().parallel_for_rows(R, 64, eff_threads, run_range);
}

// Single-range Q4_G32 batched GEMM worker (shared by gemm_batch_linear_prepared, fused QKV, and
// fused SwiGLU). Dispatches runtime I8MM -> runtime SDOT -> portable NEON/scalar FMA.
void gemm_q4_range_work(const TensorView& tv, const PreparedAct* acts, float* const* outs,
                        size_t count, uint32_t r_begin, uint32_t r_end
#if SYV10_USE_I8MM
                        ,
                        const PackedI8mmActs* pa_i8mm
#endif
) {
  const uint32_t C = tv.cols;
  const uint32_t ng = C / 32;
  const size_t row_bytes = C / 2;
#if SYV10_USE_I8MM
  if (pa_i8mm && pa_i8mm->xh_pack && pa_i8mm->count >= 8) {
    if (tv.fp32_scales()) {
      gemm_q4_i8mm_range_dp15<true>(tv, *pa_i8mm, acts, outs, r_begin, r_end);
    } else {
      gemm_q4_i8mm_range_dp15<false>(tv, *pa_i8mm, acts, outs, r_begin, r_end);
    }
    return;
  }
#endif
#if SYV10_USE_DOTPROD
  if (cpu_has_dotprod() && acts[0].q_hi && acts[0].q_lo && acts[0].xs) {
    auto run_q4_batch = [&]<bool IsF32Scale>() {
      if (count <= 4) {
        uint32_t r = r_begin;
        for (; r + 3 < r_end; r += 4) {
          if (r + 8 < r_end) {
            __builtin_prefetch(tv.data + static_cast<size_t>(r + 8) * row_bytes, 0, 1);
          }
          const uint8_t* w0 = tv.data + static_cast<size_t>(r + 0) * row_bytes;
          const uint8_t* w1 = tv.data + static_cast<size_t>(r + 1) * row_bytes;
          const uint8_t* w2 = tv.data + static_cast<size_t>(r + 2) * row_bytes;
          const uint8_t* w3 = tv.data + static_cast<size_t>(r + 3) * row_bytes;
          const size_t sb0 = static_cast<size_t>(r + 0) * ng;
          const size_t sb1 = static_cast<size_t>(r + 1) * ng;
          const size_t sb2 = static_cast<size_t>(r + 2) * ng;
          const size_t sb3 = static_cast<size_t>(r + 3) * ng;
          if (count == 2) {
            dot_q4_4rows_ntoks_direct_dp15<IsF32Scale, 2>(w0, w1, w2, w3, tv, sb0, sb1, sb2, sb3,
                                                          acts, outs, r, ng);
          } else if (count == 3) {
            dot_q4_4rows_ntoks_direct_dp15<IsF32Scale, 3>(w0, w1, w2, w3, tv, sb0, sb1, sb2, sb3,
                                                          acts, outs, r, ng);
          } else {
            dot_q4_4rows_ntoks_direct_dp15<IsF32Scale, 4>(w0, w1, w2, w3, tv, sb0, sb1, sb2, sb3,
                                                          acts, outs, r, ng);
          }
        }
        for (; r < r_end; ++r) {
          const uint8_t* wr = tv.data + static_cast<size_t>(r) * row_bytes;
          const size_t sb = static_cast<size_t>(r) * ng;
          for (size_t b = 0; b < count; ++b) {
            outs[b][r] =
                dot_q4_g32_1row_dp15(wr, tv, sb, acts[b].q_hi, acts[b].q_lo, acts[b].xs, ng);
          }
        }
        return;
      }

      const uint8x16_t mask0f = vdupq_n_u8(0x0F);
      const int8x16_t bias8 = vdupq_n_s8(8);
      int8_t w4_stack[4 * 2048];
      float ws4_stack[4 * 64];
      std::vector<int8_t> w4_heap;
      std::vector<float> ws4_heap;
      int8_t* w4_u = w4_stack;
      float* ws4_u = ws4_stack;
      if (static_cast<size_t>(C) * 4 > sizeof(w4_stack)) {
        w4_heap.resize(static_cast<size_t>(C) * 4);
        w4_u = w4_heap.data();
      }
      if (static_cast<size_t>(ng) * 4 > 256) {
        ws4_heap.resize(static_cast<size_t>(ng) * 4);
        ws4_u = ws4_heap.data();
      }

      uint32_t r = r_begin;
      for (; r + 3 < r_end; r += 4) {
        if (r + 8 < r_end) {
          __builtin_prefetch(tv.data + static_cast<size_t>(r + 8) * row_bytes, 0, 1);
        }
        const uint8_t* w0 = tv.data + static_cast<size_t>(r + 0) * row_bytes;
        const uint8_t* w1 = tv.data + static_cast<size_t>(r + 1) * row_bytes;
        const uint8_t* w2 = tv.data + static_cast<size_t>(r + 2) * row_bytes;
        const uint8_t* w3 = tv.data + static_cast<size_t>(r + 3) * row_bytes;
        const size_t sb0 = static_cast<size_t>(r + 0) * ng;
        const size_t sb1 = static_cast<size_t>(r + 1) * ng;
        const size_t sb2 = static_cast<size_t>(r + 2) * ng;
        const size_t sb3 = static_cast<size_t>(r + 3) * ng;
        for (uint32_t g = 0; g < ng; ++g) {
          int8_t* dst = w4_u + static_cast<size_t>(g) * 128;
          uint8x16_t p0 = vld1q_u8(w0 + g * 16);
          vst1q_s8(dst + 0, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8));
          vst1q_s8(dst + 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8));
          uint8x16_t p1 = vld1q_u8(w1 + g * 16);
          vst1q_s8(dst + 32, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8));
          vst1q_s8(dst + 48, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8));
          uint8x16_t p2 = vld1q_u8(w2 + g * 16);
          vst1q_s8(dst + 64, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p2, mask0f)), bias8));
          vst1q_s8(dst + 80, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p2, 4)), bias8));
          uint8x16_t p3 = vld1q_u8(w3 + g * 16);
          vst1q_s8(dst + 96, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p3, mask0f)), bias8));
          vst1q_s8(dst + 112, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p3, 4)), bias8));
          vst1q_f32(ws4_u + g * 4, load_4row_group_scales<IsF32Scale>(tv, sb0, sb1, sb2, sb3, g));
        }
        size_t b0 = 0;
        for (; b0 + 4 <= count; b0 += 4) {
          dot_q4_4rows_unpacked_ntoks_dp15<4>(w4_u, ws4_u, acts + b0, outs + b0, r, ng);
        }
        const size_t rem = count - b0;
        if (rem == 3) {
          dot_q4_4rows_unpacked_ntoks_dp15<3>(w4_u, ws4_u, acts + b0, outs + b0, r, ng);
        } else if (rem == 2) {
          dot_q4_4rows_unpacked_ntoks_dp15<2>(w4_u, ws4_u, acts + b0, outs + b0, r, ng);
        } else if (rem == 1) {
          dot_q4_4rows_unpacked_ntoks_dp15<1>(w4_u, ws4_u, acts + b0, outs + b0, r, ng);
        }
      }
      for (; r < r_end; ++r) {
        const uint8_t* wr = tv.data + static_cast<size_t>(r) * row_bytes;
        const size_t sb = static_cast<size_t>(r) * ng;
        for (size_t b = 0; b < count; ++b) {
          outs[b][r] =
              dot_q4_g32_1row_dp15(wr, tv, sb, acts[b].q_hi, acts[b].q_lo, acts[b].xs, ng);
        }
      }
    };
    if (tv.fp32_scales()) {
      run_q4_batch.template operator()<true>();
    } else {
      run_q4_batch.template operator()<false>();
    }
    return;
  }
#endif
#if !SYV10_USE_DOTPROD || defined(SYV10_RUNTIME_DOTPROD)
  size_t b0 = 0;
  for (; b0 + 4 <= count; b0 += 4) {
    float tmp[4];
    const float* xf[4] = {acts[b0].x_fp32, acts[b0 + 1].x_fp32, acts[b0 + 2].x_fp32,
                          acts[b0 + 3].x_fp32};
    for (uint32_t r = r_begin; r < r_end; ++r) {
      dot_q4_g32_row4(tv.data + static_cast<size_t>(r) * row_bytes, tv, static_cast<size_t>(r) * ng,
                      xf, ng, tmp);
      outs[b0 + 0][r] = tmp[0];
      outs[b0 + 1][r] = tmp[1];
      outs[b0 + 2][r] = tmp[2];
      outs[b0 + 3][r] = tmp[3];
    }
  }
  for (size_t b = b0; b < count; ++b) {
    for (uint32_t r = r_begin; r < r_end; ++r) {
      outs[b][r] = dot_q4_g32_row(tv.data + static_cast<size_t>(r) * row_bytes, tv,
                                  static_cast<size_t>(r) * ng, acts[b].x_fp32, ng);
    }
  }
#endif
}

void gemm_batch_linear_prepared(const TensorView& tv, const PreparedAct* acts, float* const* outs,
                                size_t count, uint32_t max_threads = 1
#if SYV10_USE_I8MM
                                ,
                                std::vector<int8_t>* i8mm_xh = nullptr,
                                std::vector<int8_t>* i8mm_xl = nullptr,
                                std::vector<float>* i8mm_xs = nullptr
#endif
) {
  const uint32_t R = tv.rows;
  const uint32_t C = tv.cols;
  if (count == 0) return;
  if (count == 1) {
    matvec_linear_prepared(tv, acts[0], outs[0], max_threads);
    return;
  }
  const uint64_t work = static_cast<uint64_t>(count) * R * C;
  const uint32_t eff_threads = (work >= 262144ULL && R >= 64) ? max_threads : 1u;

  if (tv.dtype == kDTypeQ4G32) {
#if SYV10_USE_I8MM
    PackedI8mmActs pa{};
    std::vector<int8_t> tmp_xh, tmp_xl;
    std::vector<float> tmp_xs;
    if (count >= 8 && cpu_has_i8mm() && acts[0].q_hi && acts[0].q_lo && acts[0].xs) {
      auto& xh = i8mm_xh ? *i8mm_xh : tmp_xh;
      auto& xl = i8mm_xl ? *i8mm_xl : tmp_xl;
      auto& xs = i8mm_xs ? *i8mm_xs : tmp_xs;
      pack_acts_i8mm_dp15(acts, count, C, xh, xl, xs, pa);
    }
    const PackedI8mmActs* pa_ptr = pa.xh_pack ? &pa : nullptr;
    Syv10ThreadPool::instance().parallel_for_rows(R, 32, eff_threads,
                                                  [&](uint32_t r0, uint32_t r1) {
                                                    gemm_q4_range_work(tv, acts, outs, count, r0,
                                                                       r1, pa_ptr);
                                                  });
#else
    Syv10ThreadPool::instance().parallel_for_rows(R, 32, eff_threads,
                                                  [&](uint32_t r0, uint32_t r1) {
                                                    gemm_q4_range_work(tv, acts, outs, count, r0,
                                                                       r1);
                                                  });
#endif
    return;
  }
  for (size_t b = 0; b < count; ++b) matvec_linear_prepared(tv, acts[b], outs[b], eff_threads);
}

// Fused batched QKV projection: 1 thread barrier + 1 I8MM activation pack for wq, wk, wv!
void gemm_batch_qkv_prepared(const TensorView& wq, const TensorView& wk, const TensorView& wv,
                             const PreparedAct* acts, float* const* out_q, float* const* out_k,
                             float* const* out_v, size_t count, uint32_t max_threads
#if SYV10_USE_I8MM
                             ,
                             std::vector<int8_t>& i8mm_xh, std::vector<int8_t>& i8mm_xl,
                             std::vector<float>& i8mm_xs
#endif
) {
  if (count == 0) return;
  if (count == 1 || wq.dtype != kDTypeQ4G32 || wk.dtype != kDTypeQ4G32 || wv.dtype != kDTypeQ4G32 ||
      (wq.rows % 4u) != 0 || (wk.rows % 4u) != 0 || (wv.rows % 4u) != 0) {
    gemm_batch_linear_prepared(wq, acts, out_q, count, max_threads);
    gemm_batch_linear_prepared(wk, acts, out_k, count, max_threads);
    gemm_batch_linear_prepared(wv, acts, out_v, count, max_threads);
    return;
  }
  const uint32_t Rq = wq.rows;
  const uint32_t Rk = wk.rows;
  const uint32_t Rtot = Rq + Rk + wv.rows;
  const uint64_t work = static_cast<uint64_t>(count) * Rtot * wq.cols;
  const uint32_t eff_threads = (work >= 262144ULL && Rtot >= 64) ? max_threads : 1u;
#if SYV10_USE_I8MM
  PackedI8mmActs pa{};
  if (count >= 8 && cpu_has_i8mm() && acts[0].q_hi && acts[0].q_lo && acts[0].xs) {
    pack_acts_i8mm_dp15(acts, count, wq.cols, i8mm_xh, i8mm_xl, i8mm_xs, pa);
  }
  const PackedI8mmActs* pa_ptr = pa.xh_pack ? &pa : nullptr;
#endif
  Syv10ThreadPool::instance().parallel_for_rows(Rtot, 32, eff_threads, [&](uint32_t r0, uint32_t r1) {
    if (r0 < Rq) {
      uint32_t e = std::min(r1, Rq);
      gemm_q4_range_work(wq, acts, out_q, count, r0, e
#if SYV10_USE_I8MM
                         ,
                         pa_ptr
#endif
      );
    }
    if (r1 > Rq && r0 < Rq + Rk) {
      uint32_t s = (r0 > Rq) ? (r0 - Rq) : 0u;
      uint32_t e = std::min(r1, Rq + Rk) - Rq;
      gemm_q4_range_work(wk, acts, out_k, count, s, e
#if SYV10_USE_I8MM
                         ,
                         pa_ptr
#endif
      );
    }
    if (r1 > Rq + Rk) {
      uint32_t s = (r0 > Rq + Rk) ? (r0 - Rq - Rk) : 0u;
      uint32_t e = r1 - Rq - Rk;
      gemm_q4_range_work(wv, acts, out_v, count, s, e
#if SYV10_USE_I8MM
                         ,
                         pa_ptr
#endif
      );
    }
  });
}

// Fused batched SwiGLU Gate+Up+SiLU+PrepareAct(w_down) in ONE 32-row-aligned thread barrier!
// Collapses 4 barriers (w_gate + w_up + silu_mul + prepare_act) into 1 with zero drift.
void gemm_batch_swiglu_up_fused(const TensorView& w_gate, const TensorView& w_up,
                                bool down_hadamard, const PreparedAct* in_acts,
                                float* const* gate_ptrs, float* const* up_ptrs, size_t count,
                                float* ff_rot_base, int8_t* ff_qhi_base, int8_t* ff_qlo_base,
                                float* ff_xs_base, PreparedAct* down_acts, uint32_t max_threads
#if SYV10_USE_I8MM
                                ,
                                std::vector<int8_t>& i8mm_xh, std::vector<int8_t>& i8mm_xl,
                                std::vector<float>& i8mm_xs
#endif
) {
  const uint32_t d_ff = w_gate.rows;
#if SYV10_USE_DOTPROD
  const uint32_t ng_ff = d_ff / 32;
  const bool use_dp = cpu_has_dotprod();
#endif
  for (size_t b = 0; b < count; ++b) {
    down_acts[b].x_fp32 = down_hadamard ? (ff_rot_base + b * d_ff) : gate_ptrs[b];
    down_acts[b].hadamard_applied = down_hadamard;
#if SYV10_USE_DOTPROD
    if (use_dp) {
      down_acts[b].q_hi = ff_qhi_base + b * d_ff;
      down_acts[b].q_lo = ff_qlo_base + b * d_ff;
      down_acts[b].xs = ff_xs_base + b * ng_ff;
    } else {
      down_acts[b].q_hi = nullptr;
      down_acts[b].q_lo = nullptr;
      down_acts[b].xs = nullptr;
    }
#endif
  }

  auto post_tile = [&](uint32_t r0, uint32_t r1) {
    const uint32_t len = r1 - r0;
    const uint32_t g0 = r0 / 32;
    for (size_t b = 0; b < count; ++b) {
      float* gptr = gate_ptrs[b] + r0;
      silu_mul_vec(gptr, up_ptrs[b] + r0, len);
      const float* act_src = gptr;
      if (down_hadamard) {
        float* rdst = ff_rot_base + b * d_ff + r0;
        fwht32_vec(gptr, rdst, len);
        act_src = rdst;
      }
#if SYV10_USE_DOTPROD
      if (use_dp) {
        quantize_x_g32_dual15(act_src, len, ff_qhi_base + b * d_ff + r0,
                              ff_qlo_base + b * d_ff + r0, ff_xs_base + b * ng_ff + g0);
      }
#else
      (void)act_src;
      (void)g0;
      (void)ff_qhi_base;
      (void)ff_qlo_base;
      (void)ff_xs_base;
#endif
    }
  };

  if (count == 1 || w_gate.dtype != kDTypeQ4G32 || w_up.dtype != kDTypeQ4G32 || (d_ff % 32u) != 0) {
    gemm_batch_linear_prepared(w_gate, in_acts, gate_ptrs, count, max_threads);
    gemm_batch_linear_prepared(w_up, in_acts, up_ptrs, count, max_threads);
    post_tile(0, d_ff);
    return;
  }

  const uint64_t work = static_cast<uint64_t>(count) * d_ff * w_gate.cols * 2ULL;
  const uint32_t eff_threads = (work >= 262144ULL && d_ff >= 64) ? max_threads : 1u;
#if SYV10_USE_I8MM
  PackedI8mmActs pa{};
  if (count >= 8 && cpu_has_i8mm() && in_acts[0].q_hi && in_acts[0].q_lo && in_acts[0].xs) {
    pack_acts_i8mm_dp15(in_acts, count, w_gate.cols, i8mm_xh, i8mm_xl, i8mm_xs, pa);
  }
  const PackedI8mmActs* pa_ptr = pa.xh_pack ? &pa : nullptr;
#endif
  Syv10ThreadPool::instance().parallel_for_rows_aligned(
      d_ff, 32u, 64u, eff_threads, [&](uint32_t r0, uint32_t r1) {
        gemm_q4_range_work(w_gate, in_acts, gate_ptrs, count, r0, r1
#if SYV10_USE_I8MM
                           ,
                           pa_ptr
#endif
        );
        gemm_q4_range_work(w_up, in_acts, up_ptrs, count, r0, r1
#if SYV10_USE_I8MM
                           ,
                           pa_ptr
#endif
        );
        post_tile(r0, r1);
      });
}

// ---------------------------------------------------------------------------
// Weight sub-structures (all zero-copy views into mmap)
// ---------------------------------------------------------------------------

struct MhcWeights {
  const float* norm = nullptr;
  const float* proj_pre = nullptr;   // [n_streams, d_model]
  const float* proj_post = nullptr;  // [n_streams, d_model]
  const float* proj_res = nullptr;   // [n_streams * n_streams, d_model]
  const float* bias_pre = nullptr;   // [n_streams]
  const float* bias_post = nullptr;  // [n_streams]
  const float* bias_res = nullptr;   // [n_streams * n_streams]
  float alpha_pre = 0.01f;
  float alpha_post = 0.01f;
  float alpha_res = 0.01f;
};

struct SwiGluWeights {
  TensorView w_gate;
  TensorView w_up;
  TensorView w_down;
};

struct EngramLayerWeights {
  bool present = false;
  TensorView table_2g;  // [num_buckets, engram_dim]
  TensorView table_3g;  // [num_buckets, engram_dim]
  TensorView k_proj;    // [d_model, engram_dim]
  TensorView v_proj;    // [d_model, engram_dim]
  const float* h_norm = nullptr;
  const float* k_norm = nullptr;
  float alpha = 0.0f;
};

struct PackLayerWeights {
  SwiGluWeights ffn;
  const float* router_col = nullptr;  // [d_model] FP32
  float router_bias = 0.0f;
  EngramLayerWeights engram;
};

struct PackWeights {
  std::string name;
  uint32_t d_model = 0;
  uint32_t n_layers = 0;
  uint32_t pack_ffn_dim = 0;
  uint32_t engram_num_buckets = 0;
  uint32_t engram_dim = 0;
  uint32_t engram_num_heads = 0;
  uint64_t engram_layer_mask = 0;
  std::vector<PackLayerWeights> layers;
};

struct BaseLayerWeights {
  MhcWeights mhc_attn;
  MhcWeights mhc_ffn;
  const float* conv_w = nullptr;  // [d_model * 3] if use_boundary_conv1d
  const float* attn_norm = nullptr;
  TensorView wq;
  TensorView wk;
  TensorView wv;
  TensorView wo;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  float v_res_alpha = 0.0f;
  const float* ffn_norm = nullptr;
  SwiGluWeights shared_ffn;
};

struct AsrExpertWeights {
  TensorView w_gate;
  TensorView w_up;
  TensorView w_down;
};

bool load_mhc(const std::unordered_map<std::string, TensorView>& map, const std::string& prefix,
              uint32_t d_model, uint32_t n_streams, MhcWeights& out) {
  TensorView t;
  if (!take_tensor(map, prefix + ".norm", d_model, 1, t, true)) return false;
  out.norm = t.f32();
  if (!take_tensor(map, prefix + ".proj_pre", n_streams, d_model, t, true)) return false;
  out.proj_pre = t.f32();
  if (!take_tensor(map, prefix + ".proj_post", n_streams, d_model, t, true)) return false;
  out.proj_post = t.f32();
  if (!take_tensor(map, prefix + ".proj_res", n_streams * n_streams, d_model, t, true)) return false;
  out.proj_res = t.f32();
  if (!take_tensor(map, prefix + ".bias_pre", n_streams, 1, t, true)) return false;
  out.bias_pre = t.f32();
  if (!take_tensor(map, prefix + ".bias_post", n_streams, 1, t, true)) return false;
  out.bias_post = t.f32();
  if (!take_tensor(map, prefix + ".bias_res", n_streams, n_streams, t, true)) return false;
  out.bias_res = t.f32();
  if (!take_tensor(map, prefix + ".alphas", 3, 1, t, true)) return false;
  out.alpha_pre = t.f32()[0];
  out.alpha_post = t.f32()[1];
  out.alpha_res = t.f32()[2];
  return true;
}

bool load_swiglu(const std::unordered_map<std::string, TensorView>& map, const std::string& prefix,
                 uint32_t d_model, uint32_t d_ff, SwiGluWeights& out) {
  if (!take_tensor(map, prefix + ".w_gate", d_ff, d_model, out.w_gate)) return false;
  if (!take_tensor(map, prefix + ".w_up", d_ff, d_model, out.w_up)) return false;
  if (!take_tensor(map, prefix + ".w_down", d_model, d_ff, out.w_down)) return false;
  return true;
}

bool load_pack_weights(const std::unordered_map<std::string, TensorView>& map,
                       const std::string& prefix, const std::string& pack_name, uint32_t d_model,
                       uint32_t n_layers, uint32_t pack_ffn_dim, uint64_t engram_mask,
                       uint32_t engram_buckets, uint32_t engram_dim, uint32_t engram_heads,
                       PackWeights& out) {
  out.name = pack_name;
  out.d_model = d_model;
  out.n_layers = n_layers;
  out.pack_ffn_dim = pack_ffn_dim;
  out.engram_num_buckets = engram_buckets;
  out.engram_dim = engram_dim;
  out.engram_num_heads = engram_heads;
  out.engram_layer_mask = engram_mask;
  out.layers.resize(n_layers);

  for (uint32_t l = 0; l < n_layers; ++l) {
    std::string lp = prefix + "L" + std::to_string(l);
    auto& pl = out.layers[l];
    if (!load_swiglu(map, lp + ".ffn", d_model, pack_ffn_dim, pl.ffn)) return false;
    TensorView t;
    if (!take_tensor(map, lp + ".router_col", d_model, 1, t, true)) return false;
    pl.router_col = t.f32();
    if (!take_tensor(map, lp + ".router_bias", 1, 1, t, true)) return false;
    pl.router_bias = t.f32()[0];

    bool has_eng = (l < 64) && ((engram_mask & (1ULL << l)) != 0);
    if (has_eng) {
      std::string ep = lp + ".engram";
      if (!take_tensor(map, ep + ".table_2g", engram_buckets, engram_dim, pl.engram.table_2g)) {
        return false;
      }
      if (!take_tensor(map, ep + ".table_3g", engram_buckets, engram_dim, pl.engram.table_3g)) {
        return false;
      }
      if (!take_tensor(map, ep + ".k_proj", d_model, engram_dim, pl.engram.k_proj)) return false;
      if (!take_tensor(map, ep + ".v_proj", d_model, engram_dim, pl.engram.v_proj)) return false;
      if (!take_tensor(map, ep + ".h_norm", d_model, 1, t, true)) return false;
      pl.engram.h_norm = t.f32();
      if (!take_tensor(map, ep + ".k_norm", d_model, 1, t, true)) return false;
      pl.engram.k_norm = t.f32();
      if (!take_tensor(map, ep + ".alpha", 1, 1, t, true)) return false;
      pl.engram.alpha = t.f32()[0];
      pl.engram.present = true;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Unified v10 Tokenizer (exact greedy longest-match parity with tokenizer.py)
// ---------------------------------------------------------------------------

struct StringViewHash {
  using is_transparent = void;
  size_t operator()(std::string_view sv) const noexcept {
    return std::hash<std::string_view>{}(sv);
  }
  size_t operator()(const std::string& s) const noexcept {
    return std::hash<std::string_view>{}(s);
  }
};

struct UnifiedTokenizer {
  std::vector<std::string> id_to_bytes;
  std::unordered_map<std::string, int32_t, StringViewHash, std::equal_to<>> unicode_char_to_id;
  std::unordered_map<std::string, int32_t, StringViewHash, std::equal_to<>> ascii_trie;
  std::unordered_map<std::string, int32_t, StringViewHash, std::equal_to<>> pinyin_to_id;
  std::unordered_map<std::string, int32_t, StringViewHash, std::equal_to<>> jyutping_to_id;
  size_t max_ascii_len = 1;

  bool load(const uint8_t* ptr, size_t size, uint32_t vocab_size) {
    if (vocab_size != kVocabSize) return false;
    const size_t len_bytes = static_cast<size_t>(vocab_size) * sizeof(uint16_t);
    if (len_bytes > size) return false;
    std::vector<uint16_t> lens(vocab_size);
    std::memcpy(lens.data(), ptr, len_bytes);

    id_to_bytes.resize(vocab_size);
    unicode_char_to_id.clear();
    ascii_trie.clear();
    pinyin_to_id.clear();
    jyutping_to_id.clear();
    max_ascii_len = 1;

    size_t cur = len_bytes;
    for (uint32_t i = 0; i < vocab_size; ++i) {
      if (cur + lens[i] > size) return false;
      std::string tok(reinterpret_cast<const char*>(ptr + cur), lens[i]);
      cur += lens[i];

      if (i >= kCharStart && i < kCharStart + kCharCount) {
        if (!tok.empty() && tok.rfind("<unused_char_", 0) != 0) {
          unicode_char_to_id[tok] = static_cast<int32_t>(i);
        }
      } else if (i >= kAsciiStart && i < kAsciiStart + kAsciiCount) {
        if (!tok.empty() && tok.rfind("<unused_ascii_", 0) != 0) {
          ascii_trie[tok] = static_cast<int32_t>(i);
          if (tok.size() > max_ascii_len) max_ascii_len = tok.size();
        }
      } else if (i >= kPhoneticStart && i < kPhoneticStart + kPhoneticCount) {
        if (tok.size() > 4 && tok[0] == '\t' && tok[1] == '\x1e' && tok[3] == ':') {
          ascii_trie[tok] = static_cast<int32_t>(i);
          if (tok.size() > max_ascii_len) max_ascii_len = tok.size();
          if (tok[2] == 'p') {
            pinyin_to_id[tok.substr(4)] = static_cast<int32_t>(i);
          } else if (tok[2] == 'j') {
            jyutping_to_id[tok.substr(4)] = static_cast<int32_t>(i);
          }
        }
      }
      id_to_bytes[i] = std::move(tok);
    }
    return true;
  }

  std::vector<int32_t> encode(std::string_view text, bool add_bos, bool add_eos) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 2 + 4);
    if (add_bos) ids.push_back(SYV10_BOS_ID);

    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
      unsigned char c = static_cast<unsigned char>(text[i]);
      if (c < 0x80) {
        size_t j = i;
        while (j < n && static_cast<unsigned char>(text[j]) < 0x80) ++j;
        size_t pos = i;
        while (pos < j) {
          int32_t matched_id = -1;
          size_t matched_len = 0;
          size_t max_l = std::min(max_ascii_len, j - pos);
          for (size_t l = max_l; l >= 1; --l) {
            auto it = ascii_trie.find(text.substr(pos, l));
            if (it != ascii_trie.end()) {
              matched_id = it->second;
              matched_len = l;
              break;
            }
          }
          if (matched_id >= 0) {
            ids.push_back(matched_id);
            pos += matched_len;
          } else {
            ids.push_back(static_cast<int32_t>(kByteOffset + static_cast<unsigned char>(text[pos])));
            ++pos;
          }
        }
        i = j;
      } else {
        size_t clen = 1;
        if ((c & 0xE0) == 0xC0) clen = 2;
        else if ((c & 0xF0) == 0xE0) clen = 3;
        else if ((c & 0xF8) == 0xF0) clen = 4;
        if (i + clen > n) clen = 1;
        auto it = unicode_char_to_id.find(text.substr(i, clen));
        if (it != unicode_char_to_id.end()) {
          ids.push_back(it->second);
        } else {
          for (size_t k = 0; k < clen; ++k) {
            ids.push_back(
                static_cast<int32_t>(kByteOffset + static_cast<unsigned char>(text[i + k])));
          }
        }
        i += clen;
      }
    }
    if (add_eos) ids.push_back(SYV10_EOS_ID);
    return ids;
  }

  std::string decode(const int32_t* ids, size_t count, bool skip_special) const {
    std::string out;
    out.reserve(count * 3);
    for (size_t i = 0; i < count; ++i) {
      int32_t tid = ids[i];
      if (tid < 0 || static_cast<uint32_t>(tid) >= id_to_bytes.size()) continue;
      if (skip_special &&
          (static_cast<uint32_t>(tid) < kByteOffset || static_cast<uint32_t>(tid) >= kPhoneticStart)) {
        continue;
      }
      out.append(id_to_bytes[static_cast<size_t>(tid)]);
    }
    return out;
  }
};

uint64_t estimate_active_ram(const SybaseHeader& h) {
  const uint64_t kv_dim = static_cast<uint64_t>(h.n_kv_heads) * h.head_dim;
  const uint64_t ctx_tokens = std::min<uint64_t>(h.max_seq_len, 128ULL);
  const uint64_t cand_nodes = 256ULL;
  const bool use_conv = (h.flags & kBFlagUseBoundaryConv1d) != 0;
  // Main context KV + 1-vector FP16 conv_hist + persistent FP16 cand_pool (256 nodes)
  const uint64_t kv_bytes = static_cast<uint64_t>(h.n_layers) * (ctx_tokens + cand_nodes) *
                            kv_dim * 2ULL * sizeof(uint16_t);
  const uint64_t conv_bytes =
      use_conv
          ? (static_cast<uint64_t>(h.n_layers) * (ctx_tokens + cand_nodes) * h.d_model *
             sizeof(uint16_t))
          : 0ULL;
  const uint64_t max_ff = std::max(h.shared_ffn_dim, h.pack_ffn_dim);
  const uint64_t hidden_pool_bytes = (ctx_tokens + cand_nodes) * h.d_model * sizeof(float);
  const uint64_t scratch_bytes =
      (static_cast<uint64_t>(h.d_model) * (h.mhc_streams + 16ULL) + max_ff * 12ULL +
       static_cast<uint64_t>(h.vocab_size)) *
      sizeof(float);
  return kv_bytes + conv_bytes + hidden_pool_bytes + scratch_bytes;
}

void fill_base_info(const SybaseHeader& h, syv10_base_info_t& info) {
  std::memset(&info, 0, sizeof(info));
  std::memcpy(info.format_magic, h.magic, 4);
  info.format_version = h.version;
  std::memcpy(info.tier, h.tier, sizeof(info.tier));
  info.tier[15] = '\0';

  uint32_t caps = SYV10_CAP_IME;
  if (h.engram_layer_mask != 0) caps |= SYV10_CAP_ENGRAM;
  if (h.qat_bits == 4) caps |= SYV10_CAP_Q4_G32;
  if (h.qat_bits == 3) caps |= SYV10_CAP_Q3_G32;
  if (h.flags & kBFlagQatHadamard) caps |= SYV10_CAP_HADAMARD;
  if (h.num_embedded_packs > 0) caps |= SYV10_CAP_EMBEDDED_PACKS;
  info.capabilities = caps;
  info.file_bytes = h.total_file_size;
  info.est_active_ram_bytes = estimate_active_ram(h);
  info.vocab_size = h.vocab_size;
  info.d_model = h.d_model;
  info.n_layers = h.n_layers;
  info.n_heads = h.n_heads;
  info.n_kv_heads = h.n_kv_heads;
  info.head_dim = h.head_dim;
  info.shared_ffn_dim = h.shared_ffn_dim;
  info.pack_ffn_dim = h.pack_ffn_dim;
  info.max_seq_len = h.max_seq_len;
  info.mhc_streams = h.mhc_streams;
  info.qat_bits = h.qat_bits;
  info.num_embedded_packs = h.num_embedded_packs;
  std::memcpy(info.arch_hash, h.arch_hash, 32);
}

// ---------------------------------------------------------------------------
// Core mHC / Conv1d / Engram / RoPE / Attention math
// ---------------------------------------------------------------------------

void sinkhorn_knopp_inplace(float* mat, uint32_t n, uint32_t iters) {
  // Soft-clamped log-domain Sinkhorn matching model.py::_sinkhorn_knopp_eager.
  for (uint32_t i = 0; i < n * n; ++i) {
    mat[i] = 5.0f * std::tanh(mat[i] / 5.0f);
  }
  if (n == 2) {
    float delta = 0.5f * (mat[0] + mat[3] - mat[1] - mat[2]);
    float p = sigmoid_f(delta);
    float q = 1.0f - p;
    mat[0] = p;
    mat[1] = q;
    mat[2] = q;
    mat[3] = p;
    return;
  }
  for (uint32_t it = 0; it < iters; ++it) {
    for (uint32_t r = 0; r < n; ++r) {
      float m = mat[r * n];
      for (uint32_t c = 1; c < n; ++c) m = std::max(m, mat[r * n + c]);
      float s = 0.0f;
      for (uint32_t c = 0; c < n; ++c) s += std::exp(mat[r * n + c] - m);
      float lse = m + std::log(s);
      for (uint32_t c = 0; c < n; ++c) mat[r * n + c] -= lse;
    }
    for (uint32_t c = 0; c < n; ++c) {
      float m = mat[c];
      for (uint32_t r = 1; r < n; ++r) m = std::max(m, mat[r * n + c]);
      float s = 0.0f;
      for (uint32_t r = 0; r < n; ++r) s += std::exp(mat[r * n + c] - m);
      float lse = m + std::log(s);
      for (uint32_t r = 0; r < n; ++r) mat[r * n + c] -= lse;
    }
  }
  for (uint32_t i = 0; i < n * n; ++i) mat[i] = std::exp(mat[i]);
}

void mhc_collapse(const MhcWeights& w, const float* x_streams, uint32_t n_streams, uint32_t d_model,
                  uint32_t sinkhorn_iters, float* x_summary_buf, float* h_in, float* h_post,
                  float* h_res) {
  if (n_streams == 1) {
    std::memcpy(h_in, x_streams, sizeof(float) * d_model);
    h_post[0] = 1.0f;
    h_res[0] = 1.0f;
    return;
  }

  const float inv_n = 1.0f / static_cast<float>(n_streams);
#if SYV10_USE_NEON
  if (n_streams == 2) {
    const float* s0 = x_streams;
    const float* s1 = x_streams + d_model;
    const float32x4_t vhalf = vdupq_n_f32(0.5f);
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      vst1q_f32(x_summary_buf + d, vmulq_f32(vaddq_f32(vld1q_f32(s0 + d), vld1q_f32(s1 + d)), vhalf));
    }
    for (; d < d_model; ++d) x_summary_buf[d] = (s0[d] + s1[d]) * 0.5f;
  } else {
    uint32_t d = 0;
    const float32x4_t vinv = vdupq_n_f32(inv_n);
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t acc = vld1q_f32(x_streams + d);
      for (uint32_t s = 1; s < n_streams; ++s) {
        acc = vaddq_f32(acc, vld1q_f32(x_streams + s * d_model + d));
      }
      vst1q_f32(x_summary_buf + d, vmulq_f32(acc, vinv));
    }
    for (; d < d_model; ++d) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < n_streams; ++s) acc += x_streams[s * d_model + d];
      x_summary_buf[d] = acc * inv_n;
    }
  }
#else
  for (uint32_t d = 0; d < d_model; ++d) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < n_streams; ++s) acc += x_streams[s * d_model + d];
    x_summary_buf[d] = acc * inv_n;
  }
#endif
  // SinkhornMHC uses default RMSNorm(d_model, eps=1e-5).
  rms_norm(x_summary_buf, w.norm, d_model, 1e-5f, x_summary_buf);

  float h_pre[16];
  float max_pre = -1e30f;
  for (uint32_t s = 0; s < n_streams; ++s) {
    float v = w.alpha_pre * dot_fp32(x_summary_buf, w.proj_pre + s * d_model, d_model) +
              w.bias_pre[s];
    h_pre[s] = v;
    if (v > max_pre) max_pre = v;
  }
  float sum_pre = 0.0f;
  for (uint32_t s = 0; s < n_streams; ++s) {
    h_pre[s] = std::exp(h_pre[s] - max_pre);
    sum_pre += h_pre[s];
  }
  for (uint32_t s = 0; s < n_streams; ++s) h_pre[s] /= sum_pre;

  for (uint32_t s = 0; s < n_streams; ++s) {
    float v = w.alpha_post * dot_fp32(x_summary_buf, w.proj_post + s * d_model, d_model) +
              w.bias_post[s];
    h_post[s] = 2.0f * sigmoid_f(v);
  }

  for (uint32_t idx = 0; idx < n_streams * n_streams; ++idx) {
    h_res[idx] = w.alpha_res * dot_fp32(x_summary_buf, w.proj_res + idx * d_model, d_model) +
                 w.bias_res[idx];
  }
  sinkhorn_knopp_inplace(h_res, n_streams, sinkhorn_iters);

#if SYV10_USE_NEON
  if (n_streams == 2) {
    const float* s0 = x_streams;
    const float* s1 = x_streams + d_model;
    const float p0 = h_pre[0], p1 = h_pre[1];
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t acc = vmulq_n_f32(vld1q_f32(s0 + d), p0);
      acc = vfmaq_n_f32(acc, vld1q_f32(s1 + d), p1);
      vst1q_f32(h_in + d, acc);
    }
    for (; d < d_model; ++d) h_in[d] = p0 * s0[d] + p1 * s1[d];
  } else {
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t acc = vmulq_n_f32(vld1q_f32(x_streams + d), h_pre[0]);
      for (uint32_t s = 1; s < n_streams; ++s) {
        acc = vfmaq_n_f32(acc, vld1q_f32(x_streams + s * d_model + d), h_pre[s]);
      }
      vst1q_f32(h_in + d, acc);
    }
    for (; d < d_model; ++d) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < n_streams; ++s) acc += h_pre[s] * x_streams[s * d_model + d];
      h_in[d] = acc;
    }
  }
#else
  for (uint32_t d = 0; d < d_model; ++d) {
    float acc = 0.0f;
    for (uint32_t s = 0; s < n_streams; ++s) acc += h_pre[s] * x_streams[s * d_model + d];
    h_in[d] = acc;
  }
#endif
}

void mhc_apply_residual(float* x_streams, const float* sublayer_out, const float* h_post,
                        const float* h_res, uint32_t n_streams, uint32_t d_model,
                        float* tmp_streams) {
  if (n_streams == 1) {
#if SYV10_USE_NEON
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      vst1q_f32(x_streams + d, vaddq_f32(vld1q_f32(x_streams + d), vld1q_f32(sublayer_out + d)));
    }
    for (; d < d_model; ++d) x_streams[d] += sublayer_out[d];
#else
    for (uint32_t d = 0; d < d_model; ++d) x_streams[d] += sublayer_out[d];
#endif
    return;
  }
  if (n_streams == 2) {
    // In-place 2-stream update (zero tmp_streams round-trip).
    float* s0 = x_streams;
    float* s1 = x_streams + d_model;
    const float hp0 = h_post[0], hp1 = h_post[1];
    const float r00 = h_res[0], r01 = h_res[1], r10 = h_res[2], r11 = h_res[3];
#if SYV10_USE_NEON
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t x0 = vld1q_f32(s0 + d);
      float32x4_t x1 = vld1q_f32(s1 + d);
      float32x4_t sub = vld1q_f32(sublayer_out + d);
      float32x4_t y0 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(sub, hp0), x0, r00), x1, r01);
      float32x4_t y1 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(sub, hp1), x0, r10), x1, r11);
      vst1q_f32(s0 + d, y0);
      vst1q_f32(s1 + d, y1);
    }
    for (; d < d_model; ++d) {
      float x0 = s0[d], x1 = s1[d], sub = sublayer_out[d];
      s0[d] = hp0 * sub + r00 * x0 + r01 * x1;
      s1[d] = hp1 * sub + r10 * x0 + r11 * x1;
    }
#else
    for (uint32_t d = 0; d < d_model; ++d) {
      float x0 = s0[d], x1 = s1[d], sub = sublayer_out[d];
      s0[d] = hp0 * sub + r00 * x0 + r01 * x1;
      s1[d] = hp1 * sub + r10 * x0 + r11 * x1;
    }
#endif
    return;
  }
  for (uint32_t s = 0; s < n_streams; ++s) {
    float* dst = tmp_streams + s * d_model;
    const float hp = h_post[s];
#if SYV10_USE_NEON
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t acc = vmulq_n_f32(vld1q_f32(sublayer_out + d), hp);
      for (uint32_t k = 0; k < n_streams; ++k) {
        acc = vfmaq_n_f32(acc, vld1q_f32(x_streams + k * d_model + d), h_res[s * n_streams + k]);
      }
      vst1q_f32(dst + d, acc);
    }
    for (; d < d_model; ++d) {
      float acc = hp * sublayer_out[d];
      for (uint32_t k = 0; k < n_streams; ++k) {
        acc += h_res[s * n_streams + k] * x_streams[k * d_model + d];
      }
      dst[d] = acc;
    }
#else
    for (uint32_t d = 0; d < d_model; ++d) {
      float acc = hp * sublayer_out[d];
      for (uint32_t k = 0; k < n_streams; ++k) {
        acc += h_res[s * n_streams + k] * x_streams[k * d_model + d];
      }
      dst[d] = acc;
    }
#endif
  }
  std::memcpy(x_streams, tmp_streams, sizeof(float) * n_streams * d_model);
}

// 1-vector FP16 causal boundary Conv1d: saves current pre-conv `x` into `cur_f16`, and reads
// parent (`tap1_f16`, nullable) and grandparent (`tap2_f16`, nullable) directly with zero memcpy!
void boundary_conv1d_from_taps_fp16(const float* conv_w, const uint16_t* tap1_f16,
                                    const uint16_t* tap2_f16, uint16_t* cur_f16, float* x,
                                    uint32_t d_model, bool is_reset) {
  // Always persist current pre-conv x into cur_f16 so children can read it as tap1/tap2.
  fp32_to_fp16_vec(x, cur_f16, d_model);
  if (is_reset || (!tap1_f16 && !tap2_f16)) {
#if SYV10_USE_NEON
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t x0 = vld1q_f32(x + d);
      float32x4x3_t w3 = vld3q_f32(conv_w + d * 3);
      vst1q_f32(x + d, vfmaq_f32(x0, x0, w3.val[2]));
    }
    for (; d < d_model; ++d) x[d] = x[d] + x[d] * conv_w[d * 3 + 2];
#else
    for (uint32_t d = 0; d < d_model; ++d) x[d] = x[d] + x[d] * conv_w[d * 3 + 2];
#endif
    return;
  }
#if SYV10_USE_FP16_INTRIN
  const __fp16* t1h = reinterpret_cast<const __fp16*>(tap1_f16);
  const __fp16* t2h = reinterpret_cast<const __fp16*>(tap2_f16);
  if (t1h && t2h) {
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t x0 = vld1q_f32(x + d);
      float32x4_t t1 = vcvt_f32_f16(vld1_f16(t1h + d));
      float32x4_t t2 = vcvt_f32_f16(vld1_f16(t2h + d));
      float32x4x3_t w3 = vld3q_f32(conv_w + d * 3);
      float32x4_t y = vfmaq_f32(vfmaq_f32(vmulq_f32(x0, w3.val[2]), t1, w3.val[1]), t2, w3.val[0]);
      vst1q_f32(x + d, vaddq_f32(x0, y));
    }
    for (; d < d_model; ++d) {
      const float* wd = conv_w + d * 3;
      x[d] += x[d] * wd[2] + static_cast<float>(t1h[d]) * wd[1] + static_cast<float>(t2h[d]) * wd[0];
    }
  } else if (t1h) {
    uint32_t d = 0;
    for (; d + 4 <= d_model; d += 4) {
      float32x4_t x0 = vld1q_f32(x + d);
      float32x4_t t1 = vcvt_f32_f16(vld1_f16(t1h + d));
      float32x4x3_t w3 = vld3q_f32(conv_w + d * 3);
      float32x4_t y = vfmaq_f32(vmulq_f32(x0, w3.val[2]), t1, w3.val[1]);
      vst1q_f32(x + d, vaddq_f32(x0, y));
    }
    for (; d < d_model; ++d) {
      const float* wd = conv_w + d * 3;
      x[d] += x[d] * wd[2] + static_cast<float>(t1h[d]) * wd[1];
    }
  }
#else
  for (uint32_t d = 0; d < d_model; ++d) {
    float t1 = tap1_f16 ? fp16_to_fp32(tap1_f16[d]) : 0.0f;
    float t2 = tap2_f16 ? fp16_to_fp32(tap2_f16[d]) : 0.0f;
    const float* wd = conv_w + d * 3;
    x[d] += x[d] * wd[2] + t1 * wd[1] + t2 * wd[0];
  }
#endif
}

// Grouped-KV-Head GQA attention step over one KV head `kvh` (shares K/V loads across n_rep queries!).
// `k_ctx` / `v_ctx` are head-major `[kv_cap, hd]` contiguous for this (layer, kvh).
inline void gqa_attend_kv_head(uint32_t kvh, uint32_t n_rep, uint32_t hd, float attn_scale,
                               const float* q_group, uint32_t base_kv_len, const uint16_t* k_ctx_h,
                               const uint16_t* v_ctx_h, const int32_t* anc_slots, uint32_t depth,
                               const uint16_t* tk_layer, const uint16_t* tv_layer, uint32_t kv_dim,
                               const uint16_t* kd_h, const uint16_t* vd_h, float* sc_scratch,
                               float* out_group) {
  const uint32_t total_len = base_kv_len + depth + 1u;
  // sc_scratch must hold n_rep * total_len floats
  float max_s[16];
  for (uint32_t r = 0; r < n_rep; ++r) max_s[r] = -1e30f;

  auto score_k_vec = [&](const uint16_t* kt, uint32_t col) {
#if SYV10_USE_FP16_INTRIN
    const __fp16* kh = reinterpret_cast<const __fp16*>(kt);
    if (n_rep == 4) {
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
      float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
      const float* q0 = q_group + 0 * hd;
      const float* q1 = q_group + 1 * hd;
      const float* q2 = q_group + 2 * hd;
      const float* q3 = q_group + 3 * hd;
      for (uint32_t i = 0; i + 8 <= hd; i += 8) {
        float16x8_t h8 = vld1q_f16(kh + i);
        float32x4_t k0 = vcvt_f32_f16(vget_low_f16(h8));
        float32x4_t k1 = vcvt_f32_f16(vget_high_f16(h8));
        a0 = vfmaq_f32(vfmaq_f32(a0, k0, vld1q_f32(q0 + i)), k1, vld1q_f32(q0 + i + 4));
        a1 = vfmaq_f32(vfmaq_f32(a1, k0, vld1q_f32(q1 + i)), k1, vld1q_f32(q1 + i + 4));
        a2 = vfmaq_f32(vfmaq_f32(a2, k0, vld1q_f32(q2 + i)), k1, vld1q_f32(q2 + i + 4));
        a3 = vfmaq_f32(vfmaq_f32(a3, k0, vld1q_f32(q3 + i)), k1, vld1q_f32(q3 + i + 4));
      }
      float s0 = vaddvq_f32(a0) * attn_scale;
      float s1 = vaddvq_f32(a1) * attn_scale;
      float s2 = vaddvq_f32(a2) * attn_scale;
      float s3 = vaddvq_f32(a3) * attn_scale;
      sc_scratch[0 * total_len + col] = s0;
      sc_scratch[1 * total_len + col] = s1;
      sc_scratch[2 * total_len + col] = s2;
      sc_scratch[3 * total_len + col] = s3;
      if (s0 > max_s[0]) max_s[0] = s0;
      if (s1 > max_s[1]) max_s[1] = s1;
      if (s2 > max_s[2]) max_s[2] = s2;
      if (s3 > max_s[3]) max_s[3] = s3;
      return;
    } else if (n_rep == 3) {
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f);
      const float* q0 = q_group + 0 * hd;
      const float* q1 = q_group + 1 * hd;
      const float* q2 = q_group + 2 * hd;
      for (uint32_t i = 0; i + 8 <= hd; i += 8) {
        float16x8_t h8 = vld1q_f16(kh + i);
        float32x4_t k0 = vcvt_f32_f16(vget_low_f16(h8));
        float32x4_t k1 = vcvt_f32_f16(vget_high_f16(h8));
        a0 = vfmaq_f32(vfmaq_f32(a0, k0, vld1q_f32(q0 + i)), k1, vld1q_f32(q0 + i + 4));
        a1 = vfmaq_f32(vfmaq_f32(a1, k0, vld1q_f32(q1 + i)), k1, vld1q_f32(q1 + i + 4));
        a2 = vfmaq_f32(vfmaq_f32(a2, k0, vld1q_f32(q2 + i)), k1, vld1q_f32(q2 + i + 4));
      }
      float s0 = vaddvq_f32(a0) * attn_scale;
      float s1 = vaddvq_f32(a1) * attn_scale;
      float s2 = vaddvq_f32(a2) * attn_scale;
      sc_scratch[0 * total_len + col] = s0;
      sc_scratch[1 * total_len + col] = s1;
      sc_scratch[2 * total_len + col] = s2;
      if (s0 > max_s[0]) max_s[0] = s0;
      if (s1 > max_s[1]) max_s[1] = s1;
      if (s2 > max_s[2]) max_s[2] = s2;
      return;
    }
#endif
    for (uint32_t r = 0; r < n_rep; ++r) {
      float s = dot_f16_row(kt, q_group + r * hd, hd) * attn_scale;
      sc_scratch[r * total_len + col] = s;
      if (s > max_s[r]) max_s[r] = s;
    }
  };

  auto accum_v_vec = [&](const uint16_t* vt, uint32_t col) {
#if SYV10_USE_FP16_INTRIN
    const __fp16* vh = reinterpret_cast<const __fp16*>(vt);
    if (n_rep == 4) {
      float w0 = sc_scratch[0 * total_len + col];
      float w1 = sc_scratch[1 * total_len + col];
      float w2 = sc_scratch[2 * total_len + col];
      float w3 = sc_scratch[3 * total_len + col];
      float* o0 = out_group + 0 * hd;
      float* o1 = out_group + 1 * hd;
      float* o2 = out_group + 2 * hd;
      float* o3 = out_group + 3 * hd;
      for (uint32_t i = 0; i + 8 <= hd; i += 8) {
        float16x8_t h8 = vld1q_f16(vh + i);
        float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h8));
        float32x4_t v1 = vcvt_f32_f16(vget_high_f16(h8));
        vst1q_f32(o0 + i, vfmaq_n_f32(vld1q_f32(o0 + i), v0, w0));
        vst1q_f32(o0 + i + 4, vfmaq_n_f32(vld1q_f32(o0 + i + 4), v1, w0));
        vst1q_f32(o1 + i, vfmaq_n_f32(vld1q_f32(o1 + i), v0, w1));
        vst1q_f32(o1 + i + 4, vfmaq_n_f32(vld1q_f32(o1 + i + 4), v1, w1));
        vst1q_f32(o2 + i, vfmaq_n_f32(vld1q_f32(o2 + i), v0, w2));
        vst1q_f32(o2 + i + 4, vfmaq_n_f32(vld1q_f32(o2 + i + 4), v1, w2));
        vst1q_f32(o3 + i, vfmaq_n_f32(vld1q_f32(o3 + i), v0, w3));
        vst1q_f32(o3 + i + 4, vfmaq_n_f32(vld1q_f32(o3 + i + 4), v1, w3));
      }
      return;
    } else if (n_rep == 3) {
      float w0 = sc_scratch[0 * total_len + col];
      float w1 = sc_scratch[1 * total_len + col];
      float w2 = sc_scratch[2 * total_len + col];
      float* o0 = out_group + 0 * hd;
      float* o1 = out_group + 1 * hd;
      float* o2 = out_group + 2 * hd;
      for (uint32_t i = 0; i + 8 <= hd; i += 8) {
        float16x8_t h8 = vld1q_f16(vh + i);
        float32x4_t v0 = vcvt_f32_f16(vget_low_f16(h8));
        float32x4_t v1 = vcvt_f32_f16(vget_high_f16(h8));
        vst1q_f32(o0 + i, vfmaq_n_f32(vld1q_f32(o0 + i), v0, w0));
        vst1q_f32(o0 + i + 4, vfmaq_n_f32(vld1q_f32(o0 + i + 4), v1, w0));
        vst1q_f32(o1 + i, vfmaq_n_f32(vld1q_f32(o1 + i), v0, w1));
        vst1q_f32(o1 + i + 4, vfmaq_n_f32(vld1q_f32(o1 + i + 4), v1, w1));
        vst1q_f32(o2 + i, vfmaq_n_f32(vld1q_f32(o2 + i), v0, w2));
        vst1q_f32(o2 + i + 4, vfmaq_n_f32(vld1q_f32(o2 + i + 4), v1, w2));
      }
      return;
    }
#endif
    for (uint32_t r = 0; r < n_rep; ++r) {
      add_scaled_f16_vec(out_group + r * hd, vt, sc_scratch[r * total_len + col], hd);
    }
  };

  // 1. Score main context K[0..base_kv_len-1], Trie ancestors, and self identically!
  for (uint32_t t = 0; t < base_kv_len; ++t) {
    score_k_vec(k_ctx_h + static_cast<size_t>(t) * hd, t);
  }
  for (uint32_t k = 0; k < depth; ++k) {
    score_k_vec(tk_layer + static_cast<size_t>(anc_slots[k]) * kv_dim + kvh * hd, base_kv_len + k);
  }
  score_k_vec(kd_h, total_len - 1);

  for (uint32_t r = 0; r < n_rep; ++r) {
    softmax_inplace(sc_scratch + r * total_len, total_len, max_s[r]);
  }
  std::memset(out_group, 0, sizeof(float) * n_rep * hd);

  // 2. Weighted sum of main context V, Trie ancestors V, and self V identically!
  for (uint32_t t = 0; t < base_kv_len; ++t) {
    accum_v_vec(v_ctx_h + static_cast<size_t>(t) * hd, t);
  }
  for (uint32_t k = 0; k < depth; ++k) {
    accum_v_vec(tv_layer + static_cast<size_t>(anc_slots[k]) * kv_dim + kvh * hd, base_kv_len + k);
  }
  accum_v_vec(vd_h, total_len - 1);
}

void apply_interleaved_rope(float* vec, uint32_t n_heads, uint32_t head_dim, const float* cos_p,
                            const float* sin_p) {
  const uint32_t half = head_dim / 2;
  for (uint32_t h = 0; h < n_heads; ++h) {
    float* x = vec + h * head_dim;
#if SYV10_USE_NEON
    uint32_t i = 0;
    for (; i + 4 <= half; i += 4) {
      float32x4x2_t eo = vld2q_f32(x + i * 2);
      float32x4_t c = vld1q_f32(cos_p + i);
      float32x4_t s = vld1q_f32(sin_p + i);
      float32x4x2_t out;
      out.val[0] = vfmsq_f32(vmulq_f32(eo.val[0], c), eo.val[1], s);
      out.val[1] = vfmaq_f32(vmulq_f32(eo.val[0], s), eo.val[1], c);
      vst2q_f32(x + i * 2, out);
    }
    for (; i < half; ++i) {
      float e = x[2 * i];
      float o = x[2 * i + 1];
      float c = cos_p[i];
      float s = sin_p[i];
      x[2 * i] = e * c - o * s;
      x[2 * i + 1] = e * s + o * c;
    }
#else
    for (uint32_t i = 0; i < half; ++i) {
      float e = x[2 * i];
      float o = x[2 * i + 1];
      float c = cos_p[i];
      float s = sin_p[i];
      x[2 * i] = e * c - o * s;
      x[2 * i + 1] = e * s + o * c;
    }
#endif
  }
}

inline bool is_engram_valid_token(int32_t tid) {
  return tid >= static_cast<int32_t>(kByteOffset) && tid < static_cast<int32_t>(kPhoneticStart);
}

void engram_add_delta(const EngramLayerWeights& eng, uint32_t num_buckets, uint32_t engram_dim,
                      uint32_t num_heads, uint32_t d_model, const float* h_norm, int32_t cur_tid,
                      int32_t prev1_tid, int32_t prev2_tid, float* e_buf, float* k_buf,
                      float* q_buf, float* v_buf, float* acc_out) {
  if (!eng.present || eng.alpha == 0.0f) return;
  const bool v0 = is_engram_valid_token(cur_tid);
  const bool v1 = is_engram_valid_token(prev1_tid);
  const bool v2 = is_engram_valid_token(prev2_tid);
  const bool mask_2g = v0 && v1;
  const bool mask_3g = v0 && v1 && v2;
  if (!mask_2g && !mask_3g) return;

  const uint32_t head_dim = engram_dim / num_heads;
  std::memset(e_buf, 0, sizeof(float) * engram_dim);

  // Dequantize only the needed head slices from each hash bucket.
  auto add_head_slice = [&](const TensorView& tbl, uint32_t bucket, uint32_t h) {
    const uint32_t off = h * head_dim;
    float* dst = e_buf + off;
    switch (tbl.dtype) {
      case kDTypeF32: {
        const float* src = tbl.f32() + static_cast<size_t>(bucket) * engram_dim + off;
        for (uint32_t i = 0; i < head_dim; ++i) dst[i] += src[i];
        break;
      }
      case kDTypeF16: {
        const uint16_t* src = tbl.f16() + static_cast<size_t>(bucket) * engram_dim + off;
        for (uint32_t i = 0; i < head_dim; ++i) dst[i] += fp16_to_fp32(src[i]);
        break;
      }
      case kDTypeQ8Row: {
        const int8_t* src = tbl.i8() + static_cast<size_t>(bucket) * engram_dim + off;
        const float s = tbl.scales_f32()[bucket];
        for (uint32_t i = 0; i < head_dim; ++i) dst[i] += static_cast<float>(src[i]) * s;
        break;
      }
      case kDTypeQ8G32: {
        const uint32_t ng = engram_dim / 32;
        const int8_t* row = tbl.i8() + static_cast<size_t>(bucket) * engram_dim;
        const size_t sb = static_cast<size_t>(bucket) * ng;
        for (uint32_t i = 0; i < head_dim; ++i) {
          uint32_t col = off + i;
          float s = read_group_scale(tbl, sb + (col / 32));
          dst[i] += static_cast<float>(row[col]) * s;
        }
        break;
      }
    }
  };

  const uint64_t u0 = static_cast<uint64_t>(cur_tid);
  const uint64_t u1 = static_cast<uint64_t>(prev1_tid);
  const uint64_t u2 = static_cast<uint64_t>(prev2_tid);
  for (uint32_t h = 0; h < num_heads; ++h) {
    const uint64_t pa = kEngramPrimesA[h & 3u];
    const uint64_t pb = kEngramPrimesB[h & 3u];
    const uint64_t pc = kEngramPrimesC[h & 3u];
    if (mask_2g) {
      uint32_t b2 = static_cast<uint32_t>((((u1 * pa) ^ (u0 * pb)) & 0x7FFFFFFFULL) % num_buckets);
      add_head_slice(eng.table_2g, b2, h);
    }
    if (mask_3g) {
      uint32_t b3 = static_cast<uint32_t>(
          (((u2 * pa) ^ (u1 * pb) ^ (u0 * pc)) & 0x7FFFFFFFULL) % num_buckets);
      add_head_slice(eng.table_3g, b3, h);
    }
  }

  for (uint32_t r = 0; r < d_model; ++r) {
    k_buf[r] = dot_matrix_row(eng.k_proj, r, e_buf);
    v_buf[r] = dot_matrix_row(eng.v_proj, r, e_buf);
  }
  rms_norm(k_buf, eng.k_norm, d_model, 1e-5f, k_buf);
  rms_norm(h_norm, eng.h_norm, d_model, 1e-5f, q_buf);
  float gate = sigmoid_f(dot_fp32(q_buf, k_buf, d_model) / std::sqrt(static_cast<float>(d_model)));
  float coeff = eng.alpha * gate;
  for (uint32_t d = 0; d < d_model; ++d) acc_out[d] += coeff * v_buf[d];
}

inline bool is_boundary_reset_token(int32_t tid) {
  return tid == SYV10_BOS_ID || tid == SYV10_AUDIO_START_ID || tid == SYV10_AUDIO_END_ID;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public opaque structs (immutable refcounted models + per-thread session)
// ---------------------------------------------------------------------------

struct syv10_base {
  mutable std::atomic<uint32_t> refcount{1};
  MappedRegion mmap;
  SybaseHeader hdr{};
  UnifiedTokenizer tokenizer;
  TensorView embed_tokens;
  const float* final_norm = nullptr;
  std::vector<BaseLayerWeights> layers;
  std::vector<PackWeights> embedded_packs;
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  uint32_t kv_dim = 0;
  bool use_qk_norm = false;
  bool use_value_residual = false;
  bool use_boundary_conv1d = false;
  bool qat_hadamard = false;
};

struct syv10_pack {
  mutable std::atomic<uint32_t> refcount{1};
  MappedRegion mmap;
  SypackHeader hdr{};
  PackWeights weights;
};

struct AsrAttnLoraWeights {
  TensorView qa;
  TensorView qb;
  TensorView ka;
  TensorView kb;
  TensorView va;
  TensorView vb;
  TensorView oa;
  TensorView ob;
};

struct AsrFfnLoraWeights {
  TensorView ga;
  TensorView gb;
  TensorView ua;
  TensorView ub;
  TensorView da;
  TensorView db;
};

struct syv10_asr {
  mutable std::atomic<uint32_t> refcount{1};
  MappedRegion mmap;
  SyasrHeader hdr{};
  std::vector<const float*> tap_norms;
  const float* fusion_logits = nullptr;
  const float* fusion_norm = nullptr;
  const float* proj_router = nullptr;  // [num_experts, audio_encoder_dim] FP32
  std::vector<AsrExpertWeights> experts;
  const float* out_norm = nullptr;
  TensorView ctc_neck;
  TensorView ctc_phase_proj;
  const float* ctc_norm = nullptr;
  bool has_asr_ctrl_embeds = false;
  const float* asr_ctrl_embeds = nullptr;  // [12, d_model] FP32 for IDs 4..15
  float ctc_blank_bias = 0.0f;
  bool has_speech_ffn = false;
  std::vector<SwiGluWeights> speech_ffns;
  bool has_attn_lora = false;
  uint32_t lora_rank = 0;
  float lora_scale = 0.0f;
  uint32_t lora_q_dim = 0;
  uint32_t lora_kv_dim = 0;
  std::vector<AsrAttnLoraWeights> attn_loras;
  bool has_ffn_lora = false;
  uint32_t ffn_lora_rank = 0;
  float ffn_lora_scale = 0.0f;
  uint32_t ffn_lora_ffn_dim = 0;
  std::vector<AsrFfnLoraWeights> ffn_loras;
};

struct syv10_session {
  const syv10_base_t* base = nullptr;
  std::vector<const syv10_pack_t*> mounted_packs;
  const syv10_asr_t* asr = nullptr;
  bool asr_mode = false;
  std::vector<float> lora_tmp;

  std::vector<std::string> allowed_packs;
  std::unordered_map<std::string, float> router_priors;

  // Main sequential KV cache [n_layers, kv_cap, kv_dim] FP16 + Conv1d + Engram history
  // Head-major main sequential KV cache [n_layers, n_kv_heads, kv_cap, head_dim] FP16
  // + 1-vector FP16 conv_x history [n_layers, kv_cap, d_model] + reset/engram/hidden history
  // for O(1) Backspace rollback and zero-compute commit KV promotion.
  uint32_t kv_len = 0;
  uint32_t kv_cap = 0;
  AnonBuffer<uint16_t> k_cache;
  AnonBuffer<uint16_t> v_cache;
  AnonBuffer<uint16_t> main_conv_x;       // [n_layers * kv_cap * d_model] FP16
  std::vector<uint8_t> main_reset_flags;  // [kv_cap]
  std::vector<int32_t> main_eng_ids;      // [kv_cap]
  std::vector<uint8_t> main_has_tid;      // [kv_cap]
  AnonBuffer<float> main_hidden_hist;     // [kv_cap * d_model] FP32
  int32_t engram_prev[2] = {0, 0};
  std::vector<float> last_hidden;         // [d_model]

  // Cached context tracking for IME set_context / score_candidates
  std::vector<int32_t> ctx_ids;
  bool ctx_valid = false;
  uint32_t num_threads = Syv10ThreadPool::default_threads();

  // Persistent cross-keystroke Candidate Prefix-Trie KV pool (1-vector FP16 conv_pool: 4x smaller
  // dirty RAM than 2-vector FP32, demand-paged via AnonBuffer, released via trim_memory).
  static constexpr uint32_t kMaxCandCacheNodes = 256;
  static constexpr uint32_t kMaxPredPoolNodes = 48;
  static constexpr uint32_t kMaxTier3PoolNodes = 128;
  struct CandTrieNode {
    int32_t token_id = 0;
    int32_t parent = -1;  // -1 = context root (or empty root for tier3_pool)
    uint32_t depth = 0;
    uint8_t is_reset = 0;
    int32_t eng_prev[2] = {0, 0};
  };
  struct CandTriePool {
    uint32_t cap = 0;
    bool valid = false;
    std::vector<CandTrieNode> nodes;
    std::unordered_map<uint64_t, int32_t> edge_to_node;
    AnonBuffer<uint16_t> k_pool;     // [n_layers * cap * kv_dim]
    AnonBuffer<uint16_t> v_pool;     // [n_layers * cap * kv_dim]
    AnonBuffer<uint16_t> conv_pool;  // [n_layers * cap * d_model] FP16 (1 vector/node!)
    AnonBuffer<float> hidden_pool;   // [cap * d_model]

    void ensure_capacity(uint32_t max_nodes, uint32_t n_layers, uint32_t kv_dim, uint32_t d_model,
                         bool use_conv) {
      if (cap >= max_nodes && !k_pool.empty()) return;
      cap = max_nodes;
      nodes.clear();
      nodes.reserve(cap);
      edge_to_node.clear();
      k_pool.resize_uninit(static_cast<size_t>(n_layers) * cap * kv_dim);
      v_pool.resize_uninit(static_cast<size_t>(n_layers) * cap * kv_dim);
      if (use_conv) {
        conv_pool.resize_uninit(static_cast<size_t>(n_layers) * cap * d_model);
      }
      hidden_pool.resize_uninit(static_cast<size_t>(cap) * d_model);
    }

    void invalidate() {
      valid = false;
      nodes.clear();
      edge_to_node.clear();
    }

    void release() {
      cap = 0;
      valid = false;
      std::vector<CandTrieNode>().swap(nodes);
      std::unordered_map<uint64_t, int32_t>().swap(edge_to_node);
      k_pool.release();
      v_pool.release();
      conv_pool.release();
      hidden_pool.release();
    }
  } cand_pool, pred_pool, tier3_pool;

  // Persistent Tier-3 phonetic prefix & exact-query hit cache (zero recompute on paging/appends)
  bool tier3_cache_valid = false;
  std::vector<int32_t> tier3_cached_prompt_ids;  // <bos><ime_ctx>ctx<ime_py|jp>syl_1..syl_n
  std::vector<int32_t> tier3_last_prompt_ids;
  std::vector<std::vector<int32_t>> tier3_last_allowed;
  int tier3_last_beam = 0;
  int tier3_last_topk = 0;
  std::vector<syv10_hypothesis_t> tier3_last_hyps;

  // Reusable batched-Trie scratch (zero heap allocations on hot path; released by trim_memory).
  struct BatchScratch {
    size_t cap_m = 0;
    AnonBuffer<float> b_streams;
    AnonBuffer<float> b_h_in;
    AnonBuffer<float> b_h_norm;
    AnonBuffer<float> b_rot;
    AnonBuffer<int8_t> b_qhi;
    AnonBuffer<int8_t> b_qlo;
    std::vector<float> b_xs;
    AnonBuffer<float> b_q;
    AnonBuffer<float> b_k;
    AnonBuffer<float> b_v;
    AnonBuffer<float> b_v0;
    AnonBuffer<float> b_attn;
    AnonBuffer<float> b_sub;
    AnonBuffer<float> b_gate;
    AnonBuffer<float> b_up;
    AnonBuffer<float> b_ff_rot;
    AnonBuffer<int8_t> b_ff_qhi;
    AnonBuffer<int8_t> b_ff_qlo;
    std::vector<float> b_ff_xs;
    AnonBuffer<float> b_pk_out;
    AnonBuffer<float> b_h_post;
    AnonBuffer<float> b_h_res;
    std::vector<uint8_t> b_reset;
    std::vector<PreparedAct> acts;
    std::vector<PreparedAct> down_acts;
    std::vector<PreparedAct> p_acts;
    std::vector<PreparedAct> p_down;
    std::vector<float*> ptrs_a;
    std::vector<float*> ptrs_b;
    std::vector<float*> ptrs_c;
    std::vector<float*> pg;
    std::vector<float*> pu;
    std::vector<float*> po;
    std::vector<int32_t> ancestors_flat;
    std::array<std::vector<std::pair<size_t, float>>, 16> pack_buckets;
#if SYV10_USE_I8MM
    std::vector<int8_t> i8mm_xh;
    std::vector<int8_t> i8mm_xl;
    std::vector<float> i8mm_xs;
#endif

    void ensure(size_t M, uint32_t n_streams, uint32_t D, uint32_t KVD, uint32_t max_ff) {
      if (cap_m >= M && b_streams.size() >= M * n_streams * D && b_gate.size() >= M * max_ff) {
        return;
      }
      cap_m = std::max(cap_m, M);
      b_streams.resize_uninit(cap_m * n_streams * D);
      b_h_in.resize_uninit(cap_m * D);
      b_h_norm.resize_uninit(cap_m * D);
      b_rot.resize_uninit(cap_m * D);
      b_qhi.resize_uninit(cap_m * D);
      b_qlo.resize_uninit(cap_m * D);
      b_xs.resize(cap_m * (D / 32));
      b_q.resize_uninit(cap_m * D);
      b_k.resize_uninit(cap_m * KVD);
      b_v.resize_uninit(cap_m * KVD);
      b_v0.resize_uninit(cap_m * KVD);
      b_attn.resize_uninit(cap_m * D);
      b_sub.resize_uninit(cap_m * D);
      b_gate.resize_uninit(cap_m * max_ff);
      b_up.resize_uninit(cap_m * max_ff);
      b_ff_rot.resize_uninit(cap_m * max_ff);
      b_ff_qhi.resize_uninit(cap_m * max_ff);
      b_ff_qlo.resize_uninit(cap_m * max_ff);
      b_ff_xs.resize(cap_m * (max_ff / 32));
      b_pk_out.resize_uninit(cap_m * D);
      b_h_post.resize_uninit(cap_m * 16);
      b_h_res.resize_uninit(cap_m * 256);
      b_reset.resize(cap_m);
      acts.resize(cap_m);
      down_acts.resize(cap_m);
      p_acts.resize(cap_m);
      p_down.resize(cap_m);
      ptrs_a.resize(cap_m);
      ptrs_b.resize(cap_m);
      ptrs_c.resize(cap_m);
      pg.resize(cap_m);
      pu.resize(cap_m);
      po.resize(cap_m);
    }

    void release() {
      cap_m = 0;
      b_streams.release();
      b_h_in.release();
      b_h_norm.release();
      b_rot.release();
      b_qhi.release();
      b_qlo.release();
      std::vector<float>().swap(b_xs);
      b_q.release();
      b_k.release();
      b_v.release();
      b_v0.release();
      b_attn.release();
      b_sub.release();
      b_gate.release();
      b_up.release();
      b_ff_rot.release();
      b_ff_qhi.release();
      b_ff_qlo.release();
      std::vector<float>().swap(b_ff_xs);
      b_pk_out.release();
      b_h_post.release();
      b_h_res.release();
      std::vector<uint8_t>().swap(b_reset);
      std::vector<PreparedAct>().swap(acts);
      std::vector<PreparedAct>().swap(down_acts);
      std::vector<PreparedAct>().swap(p_acts);
      std::vector<PreparedAct>().swap(p_down);
      std::vector<float*>().swap(ptrs_a);
      std::vector<float*>().swap(ptrs_b);
      std::vector<float*>().swap(ptrs_c);
      std::vector<float*>().swap(pg);
      std::vector<float*>().swap(pu);
      std::vector<float*>().swap(po);
      std::vector<int32_t>().swap(ancestors_flat);
      for (auto& b : pack_buckets) std::vector<std::pair<size_t, float>>().swap(b);
#if SYV10_USE_I8MM
      std::vector<int8_t>().swap(i8mm_xh);
      std::vector<int8_t>().swap(i8mm_xl);
      std::vector<float>().swap(i8mm_xs);
#endif
    }
  } batch_scratch;

  // Reusable per-step scratch buffers (zero heap churn during hot loop)
  std::vector<float> x_streams;
  std::vector<float> tmp_streams;
  std::vector<float> x_summary;
  std::vector<float> h_in;
  std::vector<float> h_norm;
  std::vector<float> h_rot;
  std::vector<int8_t> h_qhi;
  std::vector<int8_t> h_qlo;
  std::vector<float> h_xs;
  std::vector<float> q_buf;
  std::vector<float> k_buf;
  std::vector<float> v_buf;
  std::vector<float> v0_buf;
  std::vector<float> attn_out;
  std::vector<float> sub_out;
  std::vector<float> ffn_gate;
  std::vector<float> ffn_up;
  std::vector<float> ffn_rot;
  std::vector<int8_t> ffn_qhi;
  std::vector<int8_t> ffn_qlo;
  std::vector<float> ffn_xs;
  std::vector<float> ffn_pack_out;
  std::vector<float> ffn_total;
  std::vector<float> attn_scores;
  std::vector<float> eng_e;
  std::vector<float> eng_k;
  std::vector<float> eng_q;
  std::vector<float> eng_v;

  explicit syv10_session(const syv10_base_t* b) : base(b) {
    syv10_base_retain(base);
    init_scratch();
  }

  ~syv10_session() {
    for (const syv10_pack_t* p : mounted_packs) syv10_pack_release(p);
    if (asr) syv10_asr_release(asr);
    if (base) syv10_base_release(base);
  }

  void init_scratch() {
    const auto& h = base->hdr;
    const uint32_t D = h.d_model;
    const uint32_t max_ff =
        std::max({h.shared_ffn_dim, h.pack_ffn_dim, asr ? asr->hdr.speech_pack_ffn_dim : 0u});
    const uint32_t eng_d = std::max(h.engram_dim, 1u);

    x_streams.resize(static_cast<size_t>(h.mhc_streams) * D);
    tmp_streams.resize(static_cast<size_t>(h.mhc_streams) * D);
    x_summary.resize(D);
    h_in.resize(D);
    h_norm.resize(D);
    h_rot.resize(D);
    h_qhi.resize(D);
    h_qlo.resize(D);
    h_xs.resize(D / 32);
    q_buf.resize(D);
    k_buf.resize(base->kv_dim);
    v_buf.resize(base->kv_dim);
    v0_buf.resize(base->kv_dim);
    attn_out.resize(D);
    sub_out.resize(D);
    ffn_gate.resize(max_ff);
    ffn_up.resize(max_ff);
    ffn_rot.resize(max_ff);
    ffn_qhi.resize(max_ff);
    ffn_qlo.resize(max_ff);
    ffn_xs.resize(max_ff / 32);
    ffn_pack_out.resize(D);
    ffn_total.resize(D);
    eng_e.resize(eng_d);
    eng_k.resize(D);
    eng_q.resize(D);
    eng_v.resize(D);
    last_hidden.resize(D, 0.0f);
  }

  void ensure_kv_capacity(uint32_t needed) {
    if (needed <= kv_cap) return;
    uint32_t new_cap = std::max<uint32_t>(kv_cap ? kv_cap * 2 : 64u, needed);
    if (new_cap > base->hdr.max_seq_len) new_cap = base->hdr.max_seq_len;
    const auto& h = base->hdr;
    const uint32_t L = h.n_layers;
    const uint32_t KVH = h.n_kv_heads;
    const uint32_t HD = h.head_dim;
    const uint32_t D = h.d_model;
    AnonBuffer<uint16_t> new_k;
    AnonBuffer<uint16_t> new_v;
    new_k.resize_uninit(static_cast<size_t>(L) * KVH * new_cap * HD);
    new_v.resize_uninit(static_cast<size_t>(L) * KVH * new_cap * HD);
    if (kv_len > 0 && kv_cap > 0) {
      for (uint32_t l = 0; l < L; ++l) {
        for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
          const size_t dst_off = (static_cast<size_t>(l) * KVH + kvh) * new_cap * HD;
          const size_t src_off = (static_cast<size_t>(l) * KVH + kvh) * kv_cap * HD;
          std::memcpy(new_k.data() + dst_off, k_cache.data() + src_off,
                      sizeof(uint16_t) * kv_len * HD);
          std::memcpy(new_v.data() + dst_off, v_cache.data() + src_off,
                      sizeof(uint16_t) * kv_len * HD);
        }
      }
    }
    k_cache.swap(new_k);
    v_cache.swap(new_v);

    if (base->use_boundary_conv1d) {
      AnonBuffer<uint16_t> new_cx;
      new_cx.resize_uninit(static_cast<size_t>(L) * new_cap * D);
      if (kv_len > 0 && kv_cap > 0) {
        for (uint32_t l = 0; l < L; ++l) {
          std::memcpy(new_cx.data() + static_cast<size_t>(l) * new_cap * D,
                      main_conv_x.data() + static_cast<size_t>(l) * kv_cap * D,
                      sizeof(uint16_t) * kv_len * D);
        }
      }
      main_conv_x.swap(new_cx);
    }
    main_reset_flags.resize(new_cap, 0);
    main_eng_ids.resize(new_cap, 0);
    main_has_tid.resize(new_cap, 0);
    {
      AnonBuffer<float> new_hh;
      new_hh.resize_uninit(static_cast<size_t>(new_cap) * D);
      if (kv_len > 0 && kv_cap > 0) {
        std::memcpy(new_hh.data(), main_hidden_hist.data(), sizeof(float) * kv_len * D);
      }
      main_hidden_hist.swap(new_hh);
    }
    kv_cap = new_cap;
  }

  void invalidate_ephemeral_pools() {
    cand_pool.invalidate();
    pred_pool.invalidate();
    tier3_pool.invalidate();
    tier3_cache_valid = false;
    tier3_cached_prompt_ids.clear();
    tier3_last_prompt_ids.clear();
    tier3_last_allowed.clear();
    tier3_last_hyps.clear();
  }

  void reset_state() {
    kv_len = 0;
    engram_prev[0] = 0;
    engram_prev[1] = 0;
    std::fill(last_hidden.begin(), last_hidden.end(), 0.0f);
    ctx_ids.clear();
    ctx_valid = false;
    asr_mode = false;
    invalidate_ephemeral_pools();
  }

  void collect_active_packs(std::vector<const PackWeights*>& out) const {
    out.clear();
    auto is_allowed = [&](const std::string& name) -> bool {
      if (allowed_packs.empty()) return true;
      for (const auto& a : allowed_packs) {
        if (a == name) return true;
      }
      return false;
    };
    for (const auto& ep : base->embedded_packs) {
      if (is_allowed(ep.name)) out.push_back(&ep);
    }
    for (const syv10_pack_t* mp : mounted_packs) {
      if (is_allowed(mp->weights.name)) out.push_back(&mp->weights);
    }
  }

  void fill_pack_priors(const std::vector<const PackWeights*>& active_packs,
                        float out_priors[16]) const {
    const size_t P = active_packs.size();
    for (size_t p = 0; p < P; ++p) {
      auto it = router_priors.find(active_packs[p]->name);
      out_priors[p] = (it != router_priors.end()) ? it->second : 0.0f;
    }
  }

  PreparedAct prepare_act(const float* x, bool hadamard, float* rot_buf, int8_t* qhi_buf,
                          int8_t* qlo_buf, float* xs_buf, uint32_t cols) {
    PreparedAct act;
    if (hadamard) {
      fwht32_vec(x, rot_buf, cols);
      act.x_fp32 = rot_buf;
      act.hadamard_applied = true;
    } else {
      act.x_fp32 = x;
      act.hadamard_applied = false;
    }
#if SYV10_USE_DOTPROD
    if (cpu_has_dotprod()) {
      quantize_x_g32_dual15(act.x_fp32, cols, qhi_buf, qlo_buf, xs_buf);
      act.q_hi = qhi_buf;
      act.q_lo = qlo_buf;
      act.xs = xs_buf;
    }
#else
    (void)qhi_buf;
    (void)qlo_buf;
    (void)xs_buf;
#endif
    return act;
  }

  void run_swiglu(const SwiGluWeights& ffn, const PreparedAct& in_act, float* out) {
    const uint32_t d_ff = ffn.w_gate.rows;
    matvec_linear_prepared(ffn.w_gate, in_act, ffn_gate.data(), num_threads);
    matvec_linear_prepared(ffn.w_up, in_act, ffn_up.data(), num_threads);
    silu_mul_vec(ffn_gate.data(), ffn_up.data(), d_ff);
    PreparedAct down_act = prepare_act(ffn_gate.data(), ffn.w_down.hadamard(), ffn_rot.data(),
                                       ffn_qhi.data(), ffn_qlo.data(), ffn_xs.data(), d_ff);
    matvec_linear_prepared(ffn.w_down, down_act, out, num_threads);
  }

  // ASR-only text-position shared_ffn path with low-rank LoRA on w_gate / w_up / w_down.
  // Never called in IME mode or on audio frames -> bit-exact 0.0 drift invariant.
  void run_swiglu_with_lora(const SwiGluWeights& ffn, const PreparedAct& in_act,
                            const float* raw_h_norm, const AsrFfnLoraWeights& fl, uint32_t rank,
                            float scale, float* out) {
    const uint32_t d_ff = ffn.w_gate.rows;
    const uint32_t D = ffn.w_down.rows;
    matvec_linear_prepared(ffn.w_gate, in_act, ffn_gate.data(), num_threads);
    matvec_linear_prepared(ffn.w_up, in_act, ffn_up.data(), num_threads);
    for (uint32_t r = 0; r < rank; ++r) lora_tmp[r] = dot_matrix_row(fl.ga, r, raw_h_norm);
    for (uint32_t i = 0; i < d_ff; ++i) {
      ffn_gate[i] += scale * dot_matrix_row(fl.gb, i, lora_tmp.data());
    }
    for (uint32_t r = 0; r < rank; ++r) lora_tmp[r] = dot_matrix_row(fl.ua, r, raw_h_norm);
    for (uint32_t i = 0; i < d_ff; ++i) {
      ffn_up[i] += scale * dot_matrix_row(fl.ub, i, lora_tmp.data());
    }
    silu_mul_vec(ffn_gate.data(), ffn_up.data(), d_ff);
    PreparedAct down_act = prepare_act(ffn_gate.data(), ffn.w_down.hadamard(), ffn_rot.data(),
                                       ffn_qhi.data(), ffn_qlo.data(), ffn_xs.data(), d_ff);
    matvec_linear_prepared(ffn.w_down, down_act, out, num_threads);
    // ffn_gate still holds unrotated act = silu(g_lin) * u_lin (prepare_act writes to ffn_rot).
    for (uint32_t r = 0; r < rank; ++r) lora_tmp[r] = dot_matrix_row(fl.da, r, ffn_gate.data());
    for (uint32_t i = 0; i < D; ++i) {
      out[i] += scale * dot_matrix_row(fl.db, i, lora_tmp.data());
    }
  }

  // Single-token incremental forward pass updating head-major main KV, FP16 conv_x, and history.
  syv10_status_t step_single(const float* input_embed, int32_t engram_tid, bool is_reset,
                             bool is_audio_frame, bool has_token_id,
                             const std::vector<const PackWeights*>& active_packs) {
    const auto& h = base->hdr;
    if (kv_len >= h.max_seq_len) return SYV10_ERR_SEQ_LIMIT;
    ensure_kv_capacity(kv_len + 1);

    const uint32_t D = h.d_model;
    const uint32_t L = h.n_layers;
    const uint32_t n_streams = h.mhc_streams;
    const uint32_t n_heads = h.n_heads;
    const uint32_t n_kv = h.n_kv_heads;
    const uint32_t hd = h.head_dim;
    const uint32_t n_rep = n_heads / n_kv;
    const uint32_t KVD = base->kv_dim;
    const uint32_t pos = kv_len;

    for (uint32_t s = 0; s < n_streams; ++s) {
      std::memcpy(x_streams.data() + static_cast<size_t>(s) * D, input_embed, sizeof(float) * D);
    }

    const float* cos_p = base->rope_cos.data() + static_cast<size_t>(pos) * (hd / 2);
    const float* sin_p = base->rope_sin.data() + static_cast<size_t>(pos) * (hd / 2);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const size_t sc_need = static_cast<size_t>(n_rep) * (pos + 1);
    if (attn_scores.size() < sc_need) attn_scores.resize(sc_need);

    float pack_priors[16];
    fill_pack_priors(active_packs, pack_priors);
    main_reset_flags[pos] = is_reset ? 1 : 0;
    main_eng_ids[pos] = has_token_id ? engram_tid : 0;
    main_has_tid[pos] = has_token_id ? 1 : 0;

    float h_post[16];
    float h_res[256];

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = base->layers[l];

      // 1. mHC collapse -> Boundary Conv1d -> GQA Attention -> mHC residual
      mhc_collapse(lw.mhc_attn, x_streams.data(), n_streams, D, h.mhc_sinkhorn_iters,
                   x_summary.data(), h_in.data(), h_post, h_res);
      if (base->use_boundary_conv1d && lw.conv_w) {
        uint16_t* cx_layer = main_conv_x.data() + static_cast<size_t>(l) * kv_cap * D;
        const uint16_t* tap1 = (!is_reset && pos >= 1) ? (cx_layer + static_cast<size_t>(pos - 1) * D)
                                                       : nullptr;
        const uint16_t* tap2 =
            (!is_reset && pos >= 2 && main_reset_flags[pos - 1] == 0)
                ? (cx_layer + static_cast<size_t>(pos - 2) * D)
                : nullptr;
        boundary_conv1d_from_taps_fp16(lw.conv_w, tap1, tap2,
                                       cx_layer + static_cast<size_t>(pos) * D, h_in.data(), D,
                                       is_reset);
      }
      rms_norm(h_in.data(), lw.attn_norm, D, h.rms_norm_eps, h_norm.data());

      PreparedAct qkv_act = prepare_act(h_norm.data(), lw.wq.hadamard(), h_rot.data(),
                                        h_qhi.data(), h_qlo.data(), h_xs.data(), D);
      matvec_linear_prepared(lw.wq, qkv_act, q_buf.data(), num_threads);
      matvec_linear_prepared(lw.wk, qkv_act, k_buf.data(), num_threads);
      matvec_linear_prepared(lw.wv, qkv_act, v_buf.data(), num_threads);

      const bool use_lora = asr_mode && asr && asr->has_attn_lora;
      if (use_lora) {
        const auto& sl = asr->attn_loras[l];
        const uint32_t R = asr->lora_rank;
        const float sc = asr->lora_scale;
        const uint32_t QD = n_heads * hd;
        for (uint32_t r = 0; r < R; ++r) lora_tmp[r] = dot_matrix_row(sl.qa, r, h_norm.data());
        for (uint32_t i = 0; i < QD; ++i) q_buf[i] += sc * dot_matrix_row(sl.qb, i, lora_tmp.data());
        for (uint32_t r = 0; r < R; ++r) lora_tmp[r] = dot_matrix_row(sl.ka, r, h_norm.data());
        for (uint32_t i = 0; i < KVD; ++i) k_buf[i] += sc * dot_matrix_row(sl.kb, i, lora_tmp.data());
        for (uint32_t r = 0; r < R; ++r) lora_tmp[r] = dot_matrix_row(sl.va, r, h_norm.data());
        for (uint32_t i = 0; i < KVD; ++i) v_buf[i] += sc * dot_matrix_row(sl.vb, i, lora_tmp.data());
      }

      if (l == 0) {
        std::memcpy(v0_buf.data(), v_buf.data(), sizeof(float) * KVD);
      } else if (base->use_value_residual) {
        const float a = lw.v_res_alpha;
        const float b = 1.0f - a;
        for (uint32_t i = 0; i < KVD; ++i) v_buf[i] = b * v_buf[i] + a * v0_buf[i];
      }

      if (base->use_qk_norm) {
        for (uint32_t qh = 0; qh < n_heads; ++qh) {
          rms_norm(q_buf.data() + qh * hd, lw.q_norm, hd, h.rms_norm_eps, q_buf.data() + qh * hd);
        }
        for (uint32_t kh = 0; kh < n_kv; ++kh) {
          rms_norm(k_buf.data() + kh * hd, lw.k_norm, hd, h.rms_norm_eps, k_buf.data() + kh * hd);
        }
      }

      apply_interleaved_rope(q_buf.data(), n_heads, hd, cos_p, sin_p);
      apply_interleaved_rope(k_buf.data(), n_kv, hd, cos_p, sin_p);

      // Write head-major K/V + run grouped-KV-head causal GQA attention across [0..pos].
      for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
        uint16_t* k_h = k_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
        uint16_t* v_h = v_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
        uint16_t* kd = k_h + static_cast<size_t>(pos) * hd;
        uint16_t* vd = v_h + static_cast<size_t>(pos) * hd;
        fp32_to_fp16_vec(k_buf.data() + kvh * hd, kd, hd);
        fp32_to_fp16_vec(v_buf.data() + kvh * hd, vd, hd);

        gqa_attend_kv_head(kvh, n_rep, hd, attn_scale, q_buf.data() + kvh * n_rep * hd, pos, k_h,
                           v_h, nullptr, 0, nullptr, nullptr, KVD, kd, vd, attn_scores.data(),
                           attn_out.data() + kvh * n_rep * hd);
      }

      PreparedAct wo_act = prepare_act(attn_out.data(), lw.wo.hadamard(), h_rot.data(),
                                       h_qhi.data(), h_qlo.data(), h_xs.data(), D);
      matvec_linear_prepared(lw.wo, wo_act, sub_out.data(), num_threads);
      if (use_lora) {
        const auto& sl = asr->attn_loras[l];
        const uint32_t R = asr->lora_rank;
        const float sc = asr->lora_scale;
        for (uint32_t r = 0; r < R; ++r) lora_tmp[r] = dot_matrix_row(sl.oa, r, attn_out.data());
        for (uint32_t i = 0; i < D; ++i) sub_out[i] += sc * dot_matrix_row(sl.ob, i, lora_tmp.data());
      }
      mhc_apply_residual(x_streams.data(), sub_out.data(), h_post, h_res, n_streams, D,
                         tmp_streams.data());

      // 2. mHC collapse -> Shared FFN + Language Pack / Speech FFN -> mHC residual
      mhc_collapse(lw.mhc_ffn, x_streams.data(), n_streams, D, h.mhc_sinkhorn_iters,
                   x_summary.data(), h_in.data(), h_post, h_res);
      rms_norm(h_in.data(), lw.ffn_norm, D, h.rms_norm_eps, h_norm.data());

      PreparedAct ffn_act = prepare_act(h_norm.data(), lw.shared_ffn.w_gate.hadamard(),
                                        h_rot.data(), h_qhi.data(), h_qlo.data(), h_xs.data(), D);
      if (asr_mode && !is_audio_frame && asr && asr->has_ffn_lora) {
        run_swiglu_with_lora(lw.shared_ffn, ffn_act, h_norm.data(), asr->ffn_loras[l],
                             asr->ffn_lora_rank, asr->ffn_lora_scale, ffn_total.data());
      } else {
        run_swiglu(lw.shared_ffn, ffn_act, ffn_total.data());
      }

      if (is_audio_frame) {
        if (asr && asr->has_speech_ffn) {
          run_swiglu(asr->speech_ffns[l], ffn_act, ffn_pack_out.data());
          for (uint32_t d = 0; d < D; ++d) ffn_total[d] += ffn_pack_out[d];
        }
      } else {
        const size_t P = active_packs.size();
        if (P == 0) return SYV10_ERR_NO_ACTIVE_PACK;
        float r_logits[16];
        float r_probs[16];
        float r_weights[16];
        float max_rl = -1e30f;
        const float inv_temp = 1.0f / h.router_temperature;
        for (size_t p = 0; p < P; ++p) {
          const auto& pl = active_packs[p]->layers[l];
          float rl =
              dot_fp32(h_norm.data(), pl.router_col, D) * inv_temp + pl.router_bias + pack_priors[p];
          r_logits[p] = rl;
          if (rl > max_rl) max_rl = rl;
        }
        float sum_rp = 0.0f;
        for (size_t p = 0; p < P; ++p) {
          r_probs[p] = std::exp(r_logits[p] - max_rl);
          sum_rp += r_probs[p];
        }
        for (size_t p = 0; p < P; ++p) r_probs[p] /= sum_rp;

        const size_t k_eff = std::min<size_t>(h.router_top_k, P);
        if (k_eff < P) {
          std::memset(r_weights, 0, sizeof(float) * P);
          if (k_eff == 1) {
            size_t best = 0;
            for (size_t p = 1; p < P; ++p) {
              if (r_probs[p] > r_probs[best]) best = p;
            }
            r_weights[best] = 1.0f;
          } else {
            size_t idx[16];
            for (size_t p = 0; p < P; ++p) idx[p] = p;
            std::partial_sort(idx, idx + k_eff, idx + P,
                              [&](size_t a, size_t b) { return r_probs[a] > r_probs[b]; });
            float wsum = 0.0f;
            for (size_t j = 0; j < k_eff; ++j) wsum += r_probs[idx[j]];
            float inv_w = 1.0f / std::max(wsum, 1e-6f);
            for (size_t j = 0; j < k_eff; ++j) r_weights[idx[j]] = r_probs[idx[j]] * inv_w;
          }
        } else {
          for (size_t p = 0; p < P; ++p) r_weights[p] = r_probs[p];
        }

        for (size_t p = 0; p < P; ++p) {
          const float wp = r_weights[p];
          if (wp <= 0.0f) continue;
          const auto* pk = active_packs[p];
          const auto& pl = pk->layers[l];
          run_swiglu(pl.ffn, ffn_act, ffn_pack_out.data());
          if (has_token_id && pl.engram.present) {
            engram_add_delta(pl.engram, pk->engram_num_buckets, pk->engram_dim,
                             pk->engram_num_heads, D, h_norm.data(), engram_tid, engram_prev[1],
                             engram_prev[0], eng_e.data(), eng_k.data(), eng_q.data(), eng_v.data(),
                             ffn_pack_out.data());
          }
          for (uint32_t d = 0; d < D; ++d) ffn_total[d] += wp * ffn_pack_out[d];
        }
      }

      mhc_apply_residual(x_streams.data(), ffn_total.data(), h_post, h_res, n_streams, D,
                         tmp_streams.data());
    }

    kv_len = pos + 1;
    if (has_token_id) {
      engram_prev[0] = engram_prev[1];
      engram_prev[1] = engram_tid;
    }

    const float inv_n = 1.0f / static_cast<float>(n_streams);
    for (uint32_t d = 0; d < D; ++d) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < n_streams; ++s) acc += x_streams[s * D + d];
      h_in[d] = acc * inv_n;
    }
    rms_norm(h_in.data(), base->final_norm, D, h.rms_norm_eps, last_hidden.data());
    std::memcpy(main_hidden_hist.data() + static_cast<size_t>(pos) * D, last_hidden.data(),
                sizeof(float) * D);
    return SYV10_OK;
  }

  // Batched causal prefill of M sequential IME tokens directly into main KV cache.
  // Amortizes all QKV / O / Shared-FFN / Pack-FFN weight reads across M tokens (~4.5x faster!).
  syv10_status_t step_causal_batch_main(const int32_t* token_ids, size_t M,
                                        const std::vector<const PackWeights*>& active_packs) {
    if (M == 0) return SYV10_OK;
    const auto& h = base->hdr;
    if (kv_len + M > h.max_seq_len) return SYV10_ERR_SEQ_LIMIT;
    ensure_kv_capacity(kv_len + static_cast<uint32_t>(M));

    const uint32_t D = h.d_model;
    const uint32_t L = h.n_layers;
    const uint32_t KVD = base->kv_dim;
    const uint32_t n_streams = h.mhc_streams;
    const uint32_t n_heads = h.n_heads;
    const uint32_t n_kv = h.n_kv_heads;
    const uint32_t hd = h.head_dim;
    const uint32_t n_rep = n_heads / n_kv;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t base_pos = kv_len;
    const uint32_t max_ff = std::max(h.shared_ffn_dim, h.pack_ffn_dim);
    const size_t P = active_packs.size();
    if (P == 0) return SYV10_ERR_NO_ACTIVE_PACK;

    float pack_priors[16];
    fill_pack_priors(active_packs, pack_priors);

    auto& bs = batch_scratch;
    bs.ensure(M, n_streams, D, KVD, max_ff);

    int32_t eng_p0[64], eng_p1[64];
    int32_t cur_e0 = engram_prev[0];
    int32_t cur_e1 = engram_prev[1];
    for (size_t b = 0; b < M; ++b) {
      int32_t tid = token_ids[b];
      uint32_t pos = base_pos + static_cast<uint32_t>(b);
      uint8_t rst = is_boundary_reset_token(tid) ? 1 : 0;
      bs.b_reset[b] = rst;
      main_reset_flags[pos] = rst;
      main_eng_ids[pos] = tid;
      main_has_tid[pos] = 1;
      eng_p0[b] = cur_e0;
      eng_p1[b] = cur_e1;
      cur_e0 = cur_e1;
      cur_e1 = tid;
      dequant_row(base->embed_tokens, static_cast<uint32_t>(tid), h_in.data());
      for (uint32_t s = 0; s < n_streams; ++s) {
        std::memcpy(bs.b_streams.data() + (b * n_streams + s) * D, h_in.data(), sizeof(float) * D);
      }
    }

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = base->layers[l];

      // 1a. Parallel mHC collapse for attention
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_collapse(lw.mhc_attn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
            }
          });

      // 1b. Sequential causal Boundary Conv1d across M tokens (persists FP16 main_conv_x)
      if (base->use_boundary_conv1d && lw.conv_w) {
        uint16_t* cx_layer = main_conv_x.data() + static_cast<size_t>(l) * kv_cap * D;
        for (size_t b = 0; b < M; ++b) {
          uint32_t pos = base_pos + static_cast<uint32_t>(b);
          bool rst = (bs.b_reset[b] != 0);
          const uint16_t* tap1 =
              (!rst && pos >= 1) ? (cx_layer + static_cast<size_t>(pos - 1) * D) : nullptr;
          const uint16_t* tap2 =
              (!rst && pos >= 2 && main_reset_flags[pos - 1] == 0)
                  ? (cx_layer + static_cast<size_t>(pos - 2) * D)
                  : nullptr;
          boundary_conv1d_from_taps_fp16(lw.conv_w, tap1, tap2,
                                         cx_layer + static_cast<size_t>(pos) * D,
                                         bs.b_h_in.data() + b * D, D, rst);
        }
      }

      // 1c. Parallel RMSNorm + PrepareAct -> Fused Batched QKV
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            for (size_t b = b0; b < b1; ++b) {
              rms_norm(bs.b_h_in.data() + b * D, lw.attn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.wq.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_q.data() + b * D;
              bs.ptrs_b[b] = bs.b_k.data() + b * KVD;
              bs.ptrs_c[b] = bs.b_v.data() + b * KVD;
            }
          });
      gemm_batch_qkv_prepared(lw.wq, lw.wk, lw.wv, bs.acts.data(), bs.ptrs_a.data(),
                              bs.ptrs_b.data(), bs.ptrs_c.data(), M, num_threads
#if SYV10_USE_I8MM
                              ,
                              bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );

      // 1d. Parallel v_res + QK-Norm + RoPE + head-major KV write
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            for (size_t b = b0; b < b1; ++b) {
              if (l == 0) {
                std::memcpy(bs.b_v0.data() + b * KVD, bs.ptrs_c[b], sizeof(float) * KVD);
              } else if (base->use_value_residual) {
                const float a = lw.v_res_alpha;
                const float c = 1.0f - a;
                const float* v0p = bs.b_v0.data() + b * KVD;
                for (uint32_t i = 0; i < KVD; ++i) {
                  bs.ptrs_c[b][i] = c * bs.ptrs_c[b][i] + a * v0p[i];
                }
              }
              if (base->use_qk_norm) {
                for (uint32_t qh = 0; qh < n_heads; ++qh) {
                  rms_norm(bs.ptrs_a[b] + qh * hd, lw.q_norm, hd, h.rms_norm_eps,
                           bs.ptrs_a[b] + qh * hd);
                }
                for (uint32_t kh = 0; kh < n_kv; ++kh) {
                  rms_norm(bs.ptrs_b[b] + kh * hd, lw.k_norm, hd, h.rms_norm_eps,
                           bs.ptrs_b[b] + kh * hd);
                }
              }
              uint32_t pos = base_pos + static_cast<uint32_t>(b);
              const float* cp = base->rope_cos.data() + static_cast<size_t>(pos) * (hd / 2);
              const float* sp = base->rope_sin.data() + static_cast<size_t>(pos) * (hd / 2);
              apply_interleaved_rope(bs.ptrs_a[b], n_heads, hd, cp, sp);
              apply_interleaved_rope(bs.ptrs_b[b], n_kv, hd, cp, sp);

              for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                uint16_t* k_h = k_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
                uint16_t* v_h = v_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
                fp32_to_fp16_vec(bs.ptrs_b[b] + kvh * hd, k_h + static_cast<size_t>(pos) * hd, hd);
                fp32_to_fp16_vec(bs.ptrs_c[b] + kvh * hd, v_h + static_cast<size_t>(pos) * hd, hd);
              }
            }
          });

      // 1e. Parallel causal GQA attention across M tokens (each attends to [0..base_pos+b])
      const uint32_t max_pos = base_pos + static_cast<uint32_t>(M);
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/2, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float sc_stack[2048];
            std::vector<float> sc_heap;
            float* sc_buf = sc_stack;
            const size_t sc_need = static_cast<size_t>(n_rep) * max_pos;
            if (sc_need > 2048) {
              sc_heap.resize(sc_need);
              sc_buf = sc_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              uint32_t pos = base_pos + static_cast<uint32_t>(b);
              float* abuf = bs.b_attn.data() + b * D;
              for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                const uint16_t* k_h =
                    k_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
                const uint16_t* v_h =
                    v_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd;
                gqa_attend_kv_head(kvh, n_rep, hd, attn_scale, bs.ptrs_a[b] + kvh * n_rep * hd, pos,
                                   k_h, v_h, nullptr, 0, nullptr, nullptr, KVD,
                                   k_h + static_cast<size_t>(pos) * hd,
                                   v_h + static_cast<size_t>(pos) * hd, sc_buf,
                                   abuf + kvh * n_rep * hd);
              }
              bs.acts[b] = prepare_act(abuf, lw.wo.hadamard(), bs.b_rot.data() + b * D,
                                       bs.b_qhi.data() + b * D, bs.b_qlo.data() + b * D,
                                       bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_sub.data() + b * D;
            }
          });
      gemm_batch_linear_prepared(lw.wo, bs.acts.data(), bs.ptrs_a.data(), M, num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      // 2a. Parallel attn mHC residual + FFN mHC collapse + RMSNorm + PrepareAct
      const uint32_t sh_ff = h.shared_ffn_dim;
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_a[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
              mhc_collapse(lw.mhc_ffn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
              rms_norm(bs.b_h_in.data() + b * D, lw.ffn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.shared_ffn.w_gate.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_gate.data() + b * sh_ff;
              bs.ptrs_b[b] = bs.b_up.data() + b * sh_ff;
              bs.ptrs_c[b] = bs.b_sub.data() + b * D;
            }
          });

      // 2b. Fused Shared FFN Gate+Up+SiLU+PrepareAct -> w_down
      gemm_batch_swiglu_up_fused(lw.shared_ffn.w_gate, lw.shared_ffn.w_up,
                                 lw.shared_ffn.w_down.hadamard(), bs.acts.data(), bs.ptrs_a.data(),
                                 bs.ptrs_b.data(), M, bs.b_ff_rot.data(), bs.b_ff_qhi.data(),
                                 bs.b_ff_qlo.data(), bs.b_ff_xs.data(), bs.down_acts.data(),
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );
      gemm_batch_linear_prepared(lw.shared_ffn.w_down, bs.down_acts.data(), bs.ptrs_c.data(), M,
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      // 2c. Route all M tokens with hoisted pack_priors -> Fused Pack FFN + Engram
      const float inv_temp = 1.0f / h.router_temperature;
      for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].clear();
      for (size_t b = 0; b < M; ++b) {
        const float* hn = bs.b_h_norm.data() + b * D;
        float rl[16], rp[16];
        float max_rl = -1e30f;
        for (size_t p = 0; p < P; ++p) {
          const auto& pl = active_packs[p]->layers[l];
          float v = dot_fp32(hn, pl.router_col, D) * inv_temp + pl.router_bias + pack_priors[p];
          rl[p] = v;
          if (v > max_rl) max_rl = v;
        }
        float sum_p = 0.0f;
        for (size_t p = 0; p < P; ++p) {
          rp[p] = std::exp(rl[p] - max_rl);
          sum_p += rp[p];
        }
        for (size_t p = 0; p < P; ++p) rp[p] /= sum_p;
        const size_t k_eff = std::min<size_t>(h.router_top_k, P);
        if (k_eff == 1) {
          size_t best = 0;
          for (size_t p = 1; p < P; ++p) {
            if (rp[p] > rp[best]) best = p;
          }
          bs.pack_buckets[best].emplace_back(b, 1.0f);
        } else if (k_eff < P) {
          size_t idx[16];
          for (size_t p = 0; p < P; ++p) idx[p] = p;
          std::partial_sort(idx, idx + k_eff, idx + P,
                            [&](size_t a, size_t c) { return rp[a] > rp[c]; });
          float ws = 0.0f;
          for (size_t j = 0; j < k_eff; ++j) ws += rp[idx[j]];
          float inv_w = 1.0f / std::max(ws, 1e-6f);
          for (size_t j = 0; j < k_eff; ++j) {
            bs.pack_buckets[idx[j]].emplace_back(b, rp[idx[j]] * inv_w);
          }
        } else {
          for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].emplace_back(b, rp[p]);
        }
      }

      const uint32_t pk_ff = h.pack_ffn_dim;
      for (size_t p = 0; p < P; ++p) {
        const auto& bucket = bs.pack_buckets[p];
        const size_t K = bucket.size();
        if (K == 0) continue;
        const auto* pk = active_packs[p];
        const auto& pl = pk->layers[l];
        for (size_t j = 0; j < K; ++j) {
          size_t b = bucket[j].first;
          bs.p_acts[j] = bs.acts[b];
          bs.pg[j] = bs.b_gate.data() + j * pk_ff;
          bs.pu[j] = bs.b_up.data() + j * pk_ff;
          bs.po[j] = bs.b_pk_out.data() + j * D;
        }
        gemm_batch_swiglu_up_fused(pl.ffn.w_gate, pl.ffn.w_up, pl.ffn.w_down.hadamard(),
                                   bs.p_acts.data(), bs.pg.data(), bs.pu.data(), K,
                                   bs.b_ff_rot.data(), bs.b_ff_qhi.data(), bs.b_ff_qlo.data(),
                                   bs.b_ff_xs.data(), bs.p_down.data(), num_threads
#if SYV10_USE_I8MM
                                   ,
                                   bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
        );
        gemm_batch_linear_prepared(pl.ffn.w_down, bs.p_down.data(), bs.po.data(), K, num_threads
#if SYV10_USE_I8MM
                                   ,
                                   &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
        );
        if (pl.engram.present) {
          Syv10ThreadPool::instance().parallel_for_items(
              static_cast<uint32_t>(K), /*min_items_per_thread=*/4, num_threads,
              [&](uint32_t j0, uint32_t j1) {
                std::vector<float> ee(std::max(pk->engram_dim, 1u)), ek(D), eq(D), ev(D);
                for (size_t j = j0; j < j1; ++j) {
                  size_t b = bucket[j].first;
                  float wp = bucket[j].second;
                  engram_add_delta(pl.engram, pk->engram_num_buckets, pk->engram_dim,
                                   pk->engram_num_heads, D, bs.b_h_norm.data() + b * D,
                                   token_ids[b], eng_p1[b], eng_p0[b], ee.data(), ek.data(),
                                   eq.data(), ev.data(), bs.po[j]);
                  for (uint32_t d = 0; d < D; ++d) bs.ptrs_c[b][d] += wp * bs.po[j][d];
                }
              });
        } else {
          for (size_t j = 0; j < K; ++j) {
            size_t b = bucket[j].first;
            float wp = bucket[j].second;
            for (uint32_t d = 0; d < D; ++d) bs.ptrs_c[b][d] += wp * bs.po[j][d];
          }
        }
      }

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_c[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
            }
          });
    }

    const float inv_n = 1.0f / static_cast<float>(n_streams);
    for (size_t b = 0; b < M; ++b) {
      const float* st = bs.b_streams.data() + b * n_streams * D;
      for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_streams; ++s) acc += st[s * D + d];
        h_in[d] = acc * inv_n;
      }
      float* dst_h = main_hidden_hist.data() + static_cast<size_t>(base_pos + b) * D;
      rms_norm(h_in.data(), base->final_norm, D, h.rms_norm_eps, dst_h);
    }
    kv_len = base_pos + static_cast<uint32_t>(M);
    engram_prev[0] = cur_e0;
    engram_prev[1] = cur_e1;
    std::memcpy(last_hidden.data(),
                main_hidden_hist.data() + static_cast<size_t>(kv_len - 1) * D, sizeof(float) * D);
    return SYV10_OK;
  }

  void compute_full_logits(const float* hidden, float* out_logits, bool add_bias) const {
    const uint32_t V = base->hdr.vocab_size;
    const float bias = add_bias ? base->hdr.lm_head_bias : 0.0f;
    const TensorView& emb = base->embed_tokens;
#if SYV10_USE_DOTPROD
    if (emb.dtype == kDTypeQ8Row && cpu_has_dotprod()) {
      const uint32_t D = base->hdr.d_model;
      int8_t qh_stack[2048], ql_stack[2048];
      std::vector<int8_t> qh_heap, ql_heap;
      int8_t* qh = qh_stack;
      int8_t* ql = ql_stack;
      if (D > sizeof(qh_stack)) {
        qh_heap.resize(D);
        ql_heap.resize(D);
        qh = qh_heap.data();
        ql = ql_heap.data();
      }
      const float x_scale = quantize_vec_dual15(hidden, D, qh, ql);
      Syv10ThreadPool::instance().parallel_for_rows(
          V, 1024, num_threads, [&](uint32_t r0, uint32_t r1) {
            lm_head_q8_row_4rows_dp15(emb.i8(), emb.scales_f32(), D, r0, r1, qh, ql, x_scale, bias,
                                      out_logits);
          });
      return;
    }
#endif
#if SYV10_USE_FP16_INTRIN
    if (emb.dtype == kDTypeF16) {
      const uint32_t D = base->hdr.d_model;
      Syv10ThreadPool::instance().parallel_for_rows(
          V, 1024, num_threads, [&](uint32_t r0, uint32_t r1) {
            lm_head_f16_4rows(emb.f16(), D, r0, r1, hidden, bias, out_logits);
          });
      return;
    }
#endif
    Syv10ThreadPool::instance().parallel_for_rows(V, 1024, num_threads,
                                                  [&](uint32_t r0, uint32_t r1) {
                                                    for (uint32_t v = r0; v < r1; ++v) {
                                                      out_logits[v] =
                                                          dot_matrix_row(emb, v, hidden) + bias;
                                                    }
                                                  });
  }

  // Batched multi-beam full logits (streams embed_tokens ONCE for all 2..8 beams!).
  void compute_full_logits_batch(const float* const* hiddens, float* const* out_logits,
                                 size_t n_beams, bool add_bias) const {
    if (n_beams == 0) return;
    if (n_beams == 1 || n_beams > 8) {
      for (size_t b = 0; b < n_beams; ++b) compute_full_logits(hiddens[b], out_logits[b], add_bias);
      return;
    }
#if SYV10_USE_DOTPROD
    const uint32_t V = base->hdr.vocab_size;
    const float bias = add_bias ? base->hdr.lm_head_bias : 0.0f;
    const TensorView& emb = base->embed_tokens;
    if (emb.dtype == kDTypeQ8Row && cpu_has_dotprod()) {
      const uint32_t D = base->hdr.d_model;
      std::vector<int8_t> qh_all(n_beams * D), ql_all(n_beams * D);
      const int8_t* qh_ptrs[8];
      const int8_t* ql_ptrs[8];
      float xs[8];
      for (size_t b = 0; b < n_beams; ++b) {
        qh_ptrs[b] = qh_all.data() + b * D;
        ql_ptrs[b] = ql_all.data() + b * D;
        xs[b] = quantize_vec_dual15(hiddens[b], D, qh_all.data() + b * D, ql_all.data() + b * D);
      }
      Syv10ThreadPool::instance().parallel_for_rows(
          V, 1024, num_threads, [&](uint32_t r0, uint32_t r1) {
            lm_head_q8_row_batch_dp15(emb.i8(), emb.scales_f32(), D, r0, r1, qh_ptrs, ql_ptrs, xs,
                                      n_beams, bias, out_logits);
          });
      return;
    }
#endif
    for (size_t b = 0; b < n_beams; ++b) compute_full_logits(hiddens[b], out_logits[b], add_bias);
  }

  // Batched causal prefill of a sequential chain inside `pool` (used by Tier-3 prompt prefill).
  // `slots[0..M-1]` must form a contiguous chain with `slots[b].parent = slots[b-1]` (b>0) and
  // `slots[b].depth = start_depth + b`, with `use_main_kv = false`.
  void step_causal_batch_pool(CandTriePool& pool, const int32_t* slots, size_t M,
                              uint32_t start_depth,
                              const std::vector<const PackWeights*>& active_packs) {
    if (M == 0) return;
    if (M == 1) {
      step_pool_nodes(pool, slots, 1, start_depth, active_packs, /*use_main_kv=*/false);
      return;
    }
    const auto& h = base->hdr;
    const uint32_t D = h.d_model;
    const uint32_t L = h.n_layers;
    const uint32_t KVD = base->kv_dim;
    const uint32_t n_streams = h.mhc_streams;
    const uint32_t n_heads = h.n_heads;
    const uint32_t n_kv = h.n_kv_heads;
    const uint32_t hd = h.head_dim;
    const uint32_t n_rep = n_heads / n_kv;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t max_ff = std::max(h.shared_ffn_dim, h.pack_ffn_dim);
    const uint32_t pool_cap = pool.cap;
    const size_t P = active_packs.size();

    float pack_priors[16];
    fill_pack_priors(active_packs, pack_priors);

    auto& bs = batch_scratch;
    bs.ensure(M, n_streams, D, KVD, max_ff);

    // Precompute ancestor chain `[0 .. start_depth + M - 1]` (slots[0..M-1] extend start_depth)
    std::vector<int32_t> chain(start_depth + M);
    {
      int32_t cur = pool.nodes[static_cast<size_t>(slots[0])].parent;
      for (int k = static_cast<int>(start_depth) - 1; k >= 0; --k) {
        chain[static_cast<size_t>(k)] = cur;
        cur = pool.nodes[static_cast<size_t>(cur)].parent;
      }
      for (size_t b = 0; b < M; ++b) chain[start_depth + b] = slots[b];
    }

    for (size_t b = 0; b < M; ++b) {
      const auto& tn = pool.nodes[static_cast<size_t>(slots[b])];
      bs.b_reset[b] = tn.is_reset;
      dequant_row(base->embed_tokens, static_cast<uint32_t>(tn.token_id), h_in.data());
      for (uint32_t s = 0; s < n_streams; ++s) {
        std::memcpy(bs.b_streams.data() + (b * n_streams + s) * D, h_in.data(), sizeof(float) * D);
      }
    }

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = base->layers[l];
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_collapse(lw.mhc_attn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
            }
          });

      if (base->use_boundary_conv1d && lw.conv_w) {
        uint16_t* pc_layer = pool.conv_pool.data() + static_cast<size_t>(l) * pool_cap * D;
        for (size_t b = 0; b < M; ++b) {
          const int32_t slot = slots[b];
          const auto& tn = pool.nodes[static_cast<size_t>(slot)];
          bool rst = (tn.is_reset != 0);
          const uint16_t* tap1 = nullptr;
          const uint16_t* tap2 = nullptr;
          if (!rst && tn.parent >= 0) {
            tap1 = pc_layer + static_cast<size_t>(tn.parent) * D;
            const auto& pn = pool.nodes[static_cast<size_t>(tn.parent)];
            if (pn.is_reset == 0 && pn.parent >= 0) {
              tap2 = pc_layer + static_cast<size_t>(pn.parent) * D;
            }
          }
          boundary_conv1d_from_taps_fp16(lw.conv_w, tap1, tap2,
                                         pc_layer + static_cast<size_t>(slot) * D,
                                         bs.b_h_in.data() + b * D, D, rst);
        }
      }

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            for (size_t b = b0; b < b1; ++b) {
              rms_norm(bs.b_h_in.data() + b * D, lw.attn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.wq.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_q.data() + b * D;
              bs.ptrs_b[b] = bs.b_k.data() + b * KVD;
              bs.ptrs_c[b] = bs.b_v.data() + b * KVD;
            }
          });
      gemm_batch_qkv_prepared(lw.wq, lw.wk, lw.wv, bs.acts.data(), bs.ptrs_a.data(),
                              bs.ptrs_b.data(), bs.ptrs_c.data(), M, num_threads
#if SYV10_USE_I8MM
                              ,
                              bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );

      uint16_t* tk_layer = pool.k_pool.data() + static_cast<size_t>(l) * pool_cap * KVD;
      uint16_t* tv_layer = pool.v_pool.data() + static_cast<size_t>(l) * pool_cap * KVD;

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            for (size_t b = b0; b < b1; ++b) {
              if (l == 0) {
                std::memcpy(bs.b_v0.data() + b * KVD, bs.ptrs_c[b], sizeof(float) * KVD);
              } else if (base->use_value_residual) {
                const float a = lw.v_res_alpha;
                const float c = 1.0f - a;
                const float* v0p = bs.b_v0.data() + b * KVD;
                for (uint32_t i = 0; i < KVD; ++i) {
                  bs.ptrs_c[b][i] = c * bs.ptrs_c[b][i] + a * v0p[i];
                }
              }
              if (base->use_qk_norm) {
                for (uint32_t qh = 0; qh < n_heads; ++qh) {
                  rms_norm(bs.ptrs_a[b] + qh * hd, lw.q_norm, hd, h.rms_norm_eps,
                           bs.ptrs_a[b] + qh * hd);
                }
                for (uint32_t kh = 0; kh < n_kv; ++kh) {
                  rms_norm(bs.ptrs_b[b] + kh * hd, lw.k_norm, hd, h.rms_norm_eps,
                           bs.ptrs_b[b] + kh * hd);
                }
              }
              uint32_t pos = start_depth + static_cast<uint32_t>(b);
              const float* cp = base->rope_cos.data() + static_cast<size_t>(pos) * (hd / 2);
              const float* sp = base->rope_sin.data() + static_cast<size_t>(pos) * (hd / 2);
              apply_interleaved_rope(bs.ptrs_a[b], n_heads, hd, cp, sp);
              apply_interleaved_rope(bs.ptrs_b[b], n_kv, hd, cp, sp);
              const int32_t slot = slots[b];
              fp32_to_fp16_vec(bs.ptrs_b[b], tk_layer + static_cast<size_t>(slot) * KVD, KVD);
              fp32_to_fp16_vec(bs.ptrs_c[b], tv_layer + static_cast<size_t>(slot) * KVD, KVD);
            }
          });

      const uint32_t max_pos = start_depth + static_cast<uint32_t>(M);
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/2, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float sc_stack[2048];
            std::vector<float> sc_heap;
            float* sc_buf = sc_stack;
            const size_t sc_need = static_cast<size_t>(n_rep) * max_pos;
            if (sc_need > 2048) {
              sc_heap.resize(sc_need);
              sc_buf = sc_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              uint32_t cur_depth = start_depth + static_cast<uint32_t>(b);
              const int32_t slot = slots[b];
              const uint16_t* kd = tk_layer + static_cast<size_t>(slot) * KVD;
              const uint16_t* vd = tv_layer + static_cast<size_t>(slot) * KVD;
              float* abuf = bs.b_attn.data() + b * D;
              for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                gqa_attend_kv_head(kvh, n_rep, hd, attn_scale, bs.ptrs_a[b] + kvh * n_rep * hd, 0,
                                   nullptr, nullptr, chain.data(), cur_depth, tk_layer, tv_layer,
                                   KVD, kd + kvh * hd, vd + kvh * hd, sc_buf,
                                   abuf + kvh * n_rep * hd);
              }
              bs.acts[b] = prepare_act(abuf, lw.wo.hadamard(), bs.b_rot.data() + b * D,
                                       bs.b_qhi.data() + b * D, bs.b_qlo.data() + b * D,
                                       bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_sub.data() + b * D;
            }
          });
      gemm_batch_linear_prepared(lw.wo, bs.acts.data(), bs.ptrs_a.data(), M, num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      const uint32_t sh_ff = h.shared_ffn_dim;
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_a[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
              mhc_collapse(lw.mhc_ffn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
              rms_norm(bs.b_h_in.data() + b * D, lw.ffn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.shared_ffn.w_gate.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_gate.data() + b * sh_ff;
              bs.ptrs_b[b] = bs.b_up.data() + b * sh_ff;
              bs.ptrs_c[b] = bs.b_sub.data() + b * D;
            }
          });
      gemm_batch_swiglu_up_fused(lw.shared_ffn.w_gate, lw.shared_ffn.w_up,
                                 lw.shared_ffn.w_down.hadamard(), bs.acts.data(), bs.ptrs_a.data(),
                                 bs.ptrs_b.data(), M, bs.b_ff_rot.data(), bs.b_ff_qhi.data(),
                                 bs.b_ff_qlo.data(), bs.b_ff_xs.data(), bs.down_acts.data(),
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );
      gemm_batch_linear_prepared(lw.shared_ffn.w_down, bs.down_acts.data(), bs.ptrs_c.data(), M,
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      const float inv_temp = 1.0f / h.router_temperature;
      for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].clear();
      for (size_t b = 0; b < M; ++b) {
        const float* hn = bs.b_h_norm.data() + b * D;
        float rl[16], rp[16];
        float max_rl = -1e30f;
        for (size_t p = 0; p < P; ++p) {
          const auto& pl = active_packs[p]->layers[l];
          float v = dot_fp32(hn, pl.router_col, D) * inv_temp + pl.router_bias + pack_priors[p];
          rl[p] = v;
          if (v > max_rl) max_rl = v;
        }
        float sum_p = 0.0f;
        for (size_t p = 0; p < P; ++p) {
          rp[p] = std::exp(rl[p] - max_rl);
          sum_p += rp[p];
        }
        for (size_t p = 0; p < P; ++p) rp[p] /= sum_p;
        const size_t k_eff = std::min<size_t>(h.router_top_k, P);
        if (k_eff == 1) {
          size_t best = 0;
          for (size_t p = 1; p < P; ++p) {
            if (rp[p] > rp[best]) best = p;
          }
          bs.pack_buckets[best].emplace_back(b, 1.0f);
        } else if (k_eff < P) {
          size_t idx[16];
          for (size_t p = 0; p < P; ++p) idx[p] = p;
          std::partial_sort(idx, idx + k_eff, idx + P,
                            [&](size_t a, size_t c) { return rp[a] > rp[c]; });
          float ws = 0.0f;
          for (size_t j = 0; j < k_eff; ++j) ws += rp[idx[j]];
          float inv_w = 1.0f / std::max(ws, 1e-6f);
          for (size_t j = 0; j < k_eff; ++j) {
            bs.pack_buckets[idx[j]].emplace_back(b, rp[idx[j]] * inv_w);
          }
        } else {
          for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].emplace_back(b, rp[p]);
        }
      }

      const uint32_t pk_ff = h.pack_ffn_dim;
      for (size_t p = 0; p < P; ++p) {
        const auto& bucket = bs.pack_buckets[p];
        const size_t K = bucket.size();
        if (K == 0) continue;
        const auto* pk = active_packs[p];
        const auto& pl = pk->layers[l];
        for (size_t j = 0; j < K; ++j) {
          size_t b = bucket[j].first;
          bs.p_acts[j] = bs.acts[b];
          bs.pg[j] = bs.b_gate.data() + j * pk_ff;
          bs.pu[j] = bs.b_up.data() + j * pk_ff;
          bs.po[j] = bs.b_pk_out.data() + j * D;
        }
        gemm_batch_swiglu_up_fused(pl.ffn.w_gate, pl.ffn.w_up, pl.ffn.w_down.hadamard(),
                                   bs.p_acts.data(), bs.pg.data(), bs.pu.data(), K,
                                   bs.b_ff_rot.data(), bs.b_ff_qhi.data(), bs.b_ff_qlo.data(),
                                   bs.b_ff_xs.data(), bs.p_down.data(), num_threads
#if SYV10_USE_I8MM
                                   ,
                                   bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
        );
        gemm_batch_linear_prepared(pl.ffn.w_down, bs.p_down.data(), bs.po.data(), K, num_threads
#if SYV10_USE_I8MM
                                   ,
                                   &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
        );
        for (size_t j = 0; j < K; ++j) {
          size_t b = bucket[j].first;
          float wp = bucket[j].second;
          if (pl.engram.present) {
            const auto& tn = pool.nodes[static_cast<size_t>(slots[b])];
            engram_add_delta(pl.engram, pk->engram_num_buckets, pk->engram_dim,
                             pk->engram_num_heads, D, bs.b_h_norm.data() + b * D, tn.token_id,
                             tn.eng_prev[1], tn.eng_prev[0], eng_e.data(), eng_k.data(),
                             eng_q.data(), eng_v.data(), bs.po[j]);
          }
          for (uint32_t d = 0; d < D; ++d) bs.ptrs_c[b][d] += wp * bs.po[j][d];
        }
      }

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_c[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
            }
          });
    }

    const float inv_n = 1.0f / static_cast<float>(n_streams);
    for (size_t b = 0; b < M; ++b) {
      const float* st = bs.b_streams.data() + b * n_streams * D;
      for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_streams; ++s) acc += st[s * D + d];
        h_in[d] = acc * inv_n;
      }
      float* dst_h = pool.hidden_pool.data() + static_cast<size_t>(slots[b]) * D;
      rms_norm(h_in.data(), base->final_norm, D, h.rms_norm_eps, dst_h);
    }
  }

  // Zero-alloc unified whole-level batched Trie-GEMM evaluator for cand_pool, pred_pool, and
  // tier3_pool. All slots[0..M-1] must share the same `depth`.
  // Uses 1-vector FP16 conv_pool (zero parent memcpy!), fused QKV & SwiGLU barriers, I8MM/SDOT,
  // and grouped-KV-head GQA attention.
  void step_pool_nodes(CandTriePool& pool, const int32_t* slots, size_t M, uint32_t depth,
                       const std::vector<const PackWeights*>& active_packs, bool use_main_kv) {
    if (M == 0) return;
    const auto& h = base->hdr;
    const uint32_t D = h.d_model;
    const uint32_t L = h.n_layers;
    const uint32_t KVD = base->kv_dim;
    const uint32_t n_streams = h.mhc_streams;
    const uint32_t n_heads = h.n_heads;
    const uint32_t n_kv = h.n_kv_heads;
    const uint32_t hd = h.head_dim;
    const uint32_t n_rep = n_heads / n_kv;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t base_kv_len = use_main_kv ? kv_len : 0u;
    const uint32_t pos = base_kv_len + depth;
    const float* cos_p = base->rope_cos.data() + static_cast<size_t>(pos) * (hd / 2);
    const float* sin_p = base->rope_sin.data() + static_cast<size_t>(pos) * (hd / 2);
    const uint32_t max_ff = std::max(h.shared_ffn_dim, h.pack_ffn_dim);
    const uint32_t pool_cap = pool.cap;

    float pack_priors[16];
    fill_pack_priors(active_packs, pack_priors);

    auto& bs = batch_scratch;
    bs.ensure(M, n_streams, D, KVD, max_ff);
    if (depth > 0) {
      bs.ancestors_flat.resize(M * depth);
      for (size_t b = 0; b < M; ++b) {
        int32_t* anc = bs.ancestors_flat.data() + b * depth;
        int32_t cur = pool.nodes[static_cast<size_t>(slots[b])].parent;
        for (int k = static_cast<int>(depth) - 1; k >= 0; --k) {
          anc[k] = cur;
          cur = pool.nodes[static_cast<size_t>(cur)].parent;
        }
      }
    }

    for (size_t b = 0; b < M; ++b) {
      const int32_t slot = slots[b];
      const auto& tn = pool.nodes[static_cast<size_t>(slot)];
      bs.b_reset[b] = tn.is_reset;
      dequant_row(base->embed_tokens, static_cast<uint32_t>(tn.token_id), h_in.data());
      for (uint32_t s = 0; s < n_streams; ++s) {
        std::memcpy(bs.b_streams.data() + (b * n_streams + s) * D, h_in.data(), sizeof(float) * D);
      }
    }

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = base->layers[l];
      const uint16_t* main_cx_layer =
          (use_main_kv && base->use_boundary_conv1d && !main_conv_x.empty())
              ? (main_conv_x.data() + static_cast<size_t>(l) * kv_cap * D)
              : nullptr;
      uint16_t* pool_cx_layer =
          (base->use_boundary_conv1d && !pool.conv_pool.empty())
              ? (pool.conv_pool.data() + static_cast<size_t>(l) * pool_cap * D)
              : nullptr;

      // Parallel attn mHC collapse + 1-vector FP16 Conv1d + RMSNorm + PrepareAct!
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_collapse(lw.mhc_attn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
              if (base->use_boundary_conv1d && lw.conv_w && pool_cx_layer) {
                const int32_t slot = slots[b];
                const auto& tn = pool.nodes[static_cast<size_t>(slot)];
                const bool rst = (bs.b_reset[b] != 0);
                const uint16_t* tap1 = nullptr;
                const uint16_t* tap2 = nullptr;
                if (!rst) {
                  if (tn.parent >= 0) {
                    tap1 = pool_cx_layer + static_cast<size_t>(tn.parent) * D;
                    const auto& pn = pool.nodes[static_cast<size_t>(tn.parent)];
                    if (pn.is_reset == 0) {
                      if (pn.parent >= 0) {
                        tap2 = pool_cx_layer + static_cast<size_t>(pn.parent) * D;
                      } else if (main_cx_layer && base_kv_len >= 1) {
                        tap2 = main_cx_layer + static_cast<size_t>(base_kv_len - 1) * D;
                      }
                    }
                  } else if (main_cx_layer && base_kv_len >= 1) {
                    tap1 = main_cx_layer + static_cast<size_t>(base_kv_len - 1) * D;
                    if (base_kv_len >= 2 && main_reset_flags[base_kv_len - 1] == 0) {
                      tap2 = main_cx_layer + static_cast<size_t>(base_kv_len - 2) * D;
                    }
                  }
                }
                boundary_conv1d_from_taps_fp16(lw.conv_w, tap1, tap2,
                                               pool_cx_layer + static_cast<size_t>(slot) * D,
                                               bs.b_h_in.data() + b * D, D, rst);
              }
              rms_norm(bs.b_h_in.data() + b * D, lw.attn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.wq.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_q.data() + b * D;
              bs.ptrs_b[b] = bs.b_k.data() + b * KVD;
              bs.ptrs_c[b] = bs.b_v.data() + b * KVD;
            }
          });
      gemm_batch_qkv_prepared(lw.wq, lw.wk, lw.wv, bs.acts.data(), bs.ptrs_a.data(),
                              bs.ptrs_b.data(), bs.ptrs_c.data(), M, num_threads
#if SYV10_USE_I8MM
                              ,
                              bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );

      uint16_t* tk_layer = pool.k_pool.data() + static_cast<size_t>(l) * pool_cap * KVD;
      uint16_t* tv_layer = pool.v_pool.data() + static_cast<size_t>(l) * pool_cap * KVD;

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/2, num_threads,
          [&](uint32_t b_begin, uint32_t b_end) {
            float scores_stack[2048];
            std::vector<float> scores_heap;
            float* sc_buf = scores_stack;
            const size_t sc_need = static_cast<size_t>(n_rep) * (pos + 1);
            if (sc_need > 2048) {
              scores_heap.resize(sc_need);
              sc_buf = scores_heap.data();
            }
            for (size_t b = b_begin; b < b_end; ++b) {
              if (l == 0) {
                std::memcpy(bs.b_v0.data() + b * KVD, bs.ptrs_c[b], sizeof(float) * KVD);
              } else if (base->use_value_residual) {
                const float a = lw.v_res_alpha;
                const float c = 1.0f - a;
                const float* v0p = bs.b_v0.data() + b * KVD;
                for (uint32_t i = 0; i < KVD; ++i) {
                  bs.ptrs_c[b][i] = c * bs.ptrs_c[b][i] + a * v0p[i];
                }
              }
              if (base->use_qk_norm) {
                for (uint32_t qh = 0; qh < n_heads; ++qh) {
                  rms_norm(bs.ptrs_a[b] + qh * hd, lw.q_norm, hd, h.rms_norm_eps,
                           bs.ptrs_a[b] + qh * hd);
                }
                for (uint32_t kh = 0; kh < n_kv; ++kh) {
                  rms_norm(bs.ptrs_b[b] + kh * hd, lw.k_norm, hd, h.rms_norm_eps,
                           bs.ptrs_b[b] + kh * hd);
                }
              }
              apply_interleaved_rope(bs.ptrs_a[b], n_heads, hd, cos_p, sin_p);
              apply_interleaved_rope(bs.ptrs_b[b], n_kv, hd, cos_p, sin_p);

              const int32_t slot = slots[b];
              uint16_t* kd = tk_layer + static_cast<size_t>(slot) * KVD;
              uint16_t* vd = tv_layer + static_cast<size_t>(slot) * KVD;
              fp32_to_fp16_vec(bs.ptrs_b[b], kd, KVD);
              fp32_to_fp16_vec(bs.ptrs_c[b], vd, KVD);

              const int32_t* anc = (depth > 0) ? (bs.ancestors_flat.data() + b * depth) : nullptr;
              float* abuf = bs.b_attn.data() + b * D;
              for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                const uint16_t* k_h =
                    use_main_kv
                        ? (k_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd)
                        : nullptr;
                const uint16_t* v_h =
                    use_main_kv
                        ? (v_cache.data() + (static_cast<size_t>(l) * n_kv + kvh) * kv_cap * hd)
                        : nullptr;
                gqa_attend_kv_head(kvh, n_rep, hd, attn_scale, bs.ptrs_a[b] + kvh * n_rep * hd,
                                   base_kv_len, k_h, v_h, anc, depth, tk_layer, tv_layer, KVD,
                                   kd + kvh * hd, vd + kvh * hd, sc_buf, abuf + kvh * n_rep * hd);
              }
              bs.acts[b] = prepare_act(abuf, lw.wo.hadamard(), bs.b_rot.data() + b * D,
                                       bs.b_qhi.data() + b * D, bs.b_qlo.data() + b * D,
                                       bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_sub.data() + b * D;
            }
          });
      gemm_batch_linear_prepared(lw.wo, bs.acts.data(), bs.ptrs_a.data(), M, num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      // Fuse attention mHC residual + FFN mHC collapse + FFN RMSNorm + FWHT+Quant across tokens!
      const uint32_t sh_ff = h.shared_ffn_dim;
      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b_begin, uint32_t b_end) {
            float xsum_stack[2048];
            std::vector<float> xsum_heap;
            float* xsum = xsum_stack;
            if (D > 2048) {
              xsum_heap.resize(D);
              xsum = xsum_heap.data();
            }
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b_begin; b < b_end; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_a[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
              mhc_collapse(lw.mhc_ffn, bs.b_streams.data() + b * n_streams * D, n_streams, D,
                           h.mhc_sinkhorn_iters, xsum, bs.b_h_in.data() + b * D,
                           bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256);
              rms_norm(bs.b_h_in.data() + b * D, lw.ffn_norm, D, h.rms_norm_eps,
                       bs.b_h_norm.data() + b * D);
              bs.acts[b] = prepare_act(bs.b_h_norm.data() + b * D, lw.shared_ffn.w_gate.hadamard(),
                                       bs.b_rot.data() + b * D, bs.b_qhi.data() + b * D,
                                       bs.b_qlo.data() + b * D, bs.b_xs.data() + b * (D / 32), D);
              bs.ptrs_a[b] = bs.b_gate.data() + b * sh_ff;
              bs.ptrs_b[b] = bs.b_up.data() + b * sh_ff;
              bs.ptrs_c[b] = bs.b_sub.data() + b * D;
            }
          });
      gemm_batch_swiglu_up_fused(lw.shared_ffn.w_gate, lw.shared_ffn.w_up,
                                 lw.shared_ffn.w_down.hadamard(), bs.acts.data(), bs.ptrs_a.data(),
                                 bs.ptrs_b.data(), M, bs.b_ff_rot.data(), bs.b_ff_qhi.data(),
                                 bs.b_ff_qlo.data(), bs.b_ff_xs.data(), bs.down_acts.data(),
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
      );
      gemm_batch_linear_prepared(lw.shared_ffn.w_down, bs.down_acts.data(), bs.ptrs_c.data(), M,
                                 num_threads
#if SYV10_USE_I8MM
                                 ,
                                 &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
      );

      // Route each node and bucket by pack (zero alloc + hoisted pack_priors).
      const size_t P = active_packs.size();
      const float inv_temp = 1.0f / h.router_temperature;
      for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].clear();
      for (size_t b = 0; b < M; ++b) {
        const float* hn = bs.b_h_norm.data() + b * D;
        float rl[16], rp[16];
        float max_rl = -1e30f;
        for (size_t p = 0; p < P; ++p) {
          const auto& pl = active_packs[p]->layers[l];
          float v = dot_fp32(hn, pl.router_col, D) * inv_temp + pl.router_bias + pack_priors[p];
          rl[p] = v;
          if (v > max_rl) max_rl = v;
        }
        float sum_p = 0.0f;
        for (size_t p = 0; p < P; ++p) {
          rp[p] = std::exp(rl[p] - max_rl);
          sum_p += rp[p];
        }
        for (size_t p = 0; p < P; ++p) rp[p] /= sum_p;

        const size_t k_eff = std::min<size_t>(h.router_top_k, P);
        if (k_eff == 1) {
          size_t best = 0;
          for (size_t p = 1; p < P; ++p) {
            if (rp[p] > rp[best]) best = p;
          }
          bs.pack_buckets[best].emplace_back(b, 1.0f);
        } else if (k_eff < P) {
          size_t idx[16];
          for (size_t p = 0; p < P; ++p) idx[p] = p;
          std::partial_sort(idx, idx + k_eff, idx + P,
                            [&](size_t a, size_t c) { return rp[a] > rp[c]; });
          float ws = 0.0f;
          for (size_t j = 0; j < k_eff; ++j) ws += rp[idx[j]];
          float inv_w = 1.0f / std::max(ws, 1e-6f);
          for (size_t j = 0; j < k_eff; ++j) {
            bs.pack_buckets[idx[j]].emplace_back(b, rp[idx[j]] * inv_w);
          }
        } else {
          for (size_t p = 0; p < P; ++p) bs.pack_buckets[p].emplace_back(b, rp[p]);
        }
      }

      const uint32_t pk_ff = h.pack_ffn_dim;
      for (size_t p = 0; p < P; ++p) {
        const auto& bucket = bs.pack_buckets[p];
        const size_t K = bucket.size();
        if (K == 0) continue;
        const auto* pk = active_packs[p];
        const auto& pl = pk->layers[l];
        for (size_t j = 0; j < K; ++j) {
          size_t b = bucket[j].first;
          bs.p_acts[j] = bs.acts[b];
          bs.pg[j] = bs.b_gate.data() + j * pk_ff;
          bs.pu[j] = bs.b_up.data() + j * pk_ff;
          bs.po[j] = bs.b_pk_out.data() + j * D;
        }
        gemm_batch_swiglu_up_fused(pl.ffn.w_gate, pl.ffn.w_up, pl.ffn.w_down.hadamard(),
                                   bs.p_acts.data(), bs.pg.data(), bs.pu.data(), K,
                                   bs.b_ff_rot.data(), bs.b_ff_qhi.data(), bs.b_ff_qlo.data(),
                                   bs.b_ff_xs.data(), bs.p_down.data(), num_threads
#if SYV10_USE_I8MM
                                   ,
                                   bs.i8mm_xh, bs.i8mm_xl, bs.i8mm_xs
#endif
        );
        gemm_batch_linear_prepared(pl.ffn.w_down, bs.p_down.data(), bs.po.data(), K, num_threads
#if SYV10_USE_I8MM
                                   ,
                                   &bs.i8mm_xh, &bs.i8mm_xl, &bs.i8mm_xs
#endif
        );
        if (pl.engram.present) {
          Syv10ThreadPool::instance().parallel_for_items(
              static_cast<uint32_t>(K), /*min_items_per_thread=*/4, num_threads,
              [&](uint32_t j0, uint32_t j1) {
                std::vector<float> ee(std::max(pk->engram_dim, 1u)), ek(D), eq(D), ev(D);
                for (size_t j = j0; j < j1; ++j) {
                  size_t b = bucket[j].first;
                  float wp = bucket[j].second;
                  const auto& tn = pool.nodes[static_cast<size_t>(slots[b])];
                  engram_add_delta(pl.engram, pk->engram_num_buckets, pk->engram_dim,
                                   pk->engram_num_heads, D, bs.b_h_norm.data() + b * D, tn.token_id,
                                   tn.eng_prev[1], tn.eng_prev[0], ee.data(), ek.data(), eq.data(),
                                   ev.data(), bs.po[j]);
                  for (uint32_t d = 0; d < D; ++d) bs.ptrs_c[b][d] += wp * bs.po[j][d];
                }
              });
        } else {
          for (size_t j = 0; j < K; ++j) {
            size_t b = bucket[j].first;
            float wp = bucket[j].second;
            for (uint32_t d = 0; d < D; ++d) bs.ptrs_c[b][d] += wp * bs.po[j][d];
          }
        }
      }

      Syv10ThreadPool::instance().parallel_for_items(
          static_cast<uint32_t>(M), /*min_items_per_thread=*/4, num_threads,
          [&](uint32_t b0, uint32_t b1) {
            std::vector<float> tmp_st_heap;
            float* tmp_st = nullptr;
            if (n_streams > 2) {
              tmp_st_heap.resize(static_cast<size_t>(n_streams) * D);
              tmp_st = tmp_st_heap.data();
            }
            for (size_t b = b0; b < b1; ++b) {
              mhc_apply_residual(bs.b_streams.data() + b * n_streams * D, bs.ptrs_c[b],
                                 bs.b_h_post.data() + b * 16, bs.b_h_res.data() + b * 256,
                                 n_streams, D, tmp_st);
            }
          });
    }

    const float inv_n = 1.0f / static_cast<float>(n_streams);
    for (size_t b = 0; b < M; ++b) {
      const float* st = bs.b_streams.data() + b * n_streams * D;
      for (uint32_t d = 0; d < D; ++d) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_streams; ++s) acc += st[s * D + d];
        h_in[d] = acc * inv_n;
      }
      float* dst_h = pool.hidden_pool.data() + static_cast<size_t>(slots[b]) * D;
      rms_norm(h_in.data(), base->final_norm, D, h.rms_norm_eps, dst_h);
    }
  }

  // Persistent Cross-Keystroke Prefix-Trie candidate scoring sharing cached context KV.
  // Automatically chunks large/diverse candidate sets (>kMaxCandCacheNodes) with zero OOM drops!
  syv10_status_t score_token_seqs_from_current_kv(const std::vector<std::vector<int32_t>>& seqs,
                                                  float* out_scores, int length_norm,
                                                  uint32_t score_flags = SYV10_SCORE_SELF_NORM) {
    const size_t N = seqs.size();
    if (N == 0) return SYV10_OK;
    if (kv_len == 0) return SYV10_ERR_INVALID_ARG;

    std::vector<const PackWeights*> active_packs;
    collect_active_packs(active_packs);
    if (active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

    const auto& h = base->hdr;
    const uint32_t D = h.d_model;
    const uint32_t L = h.n_layers;
    const uint32_t KVD = base->kv_dim;
    const float bias = h.lm_head_bias;

    uint32_t max_cand_len = 0;
    for (const auto& s : seqs) {
      if (s.size() > max_cand_len) max_cand_len = static_cast<uint32_t>(s.size());
    }
    if (kv_len + max_cand_len > h.max_seq_len) return SYV10_ERR_SEQ_LIMIT;

    const uint32_t min_cap = std::max<uint32_t>(kMaxCandCacheNodes, max_cand_len + 8u);
    cand_pool.ensure_capacity(min_cap, L, KVD, D, base->use_boundary_conv1d);
    if (!cand_pool.valid) {
      cand_pool.nodes.clear();
      cand_pool.edge_to_node.clear();
      cand_pool.valid = true;
    }

    auto score_range = [&](size_t c_begin, size_t c_end,
                           std::vector<std::vector<int32_t>>& new_by_depth,
                           std::vector<std::vector<int32_t>>& seq_parents) -> bool {
      const size_t cnt = c_end - c_begin;
      new_by_depth.assign(max_cand_len, {});
      seq_parents.resize(cnt);
      const size_t orig_nodes = cand_pool.nodes.size();
      std::vector<uint64_t> added_keys;
      for (size_t ci = 0; ci < cnt; ++ci) {
        const auto& s = seqs[c_begin + ci];
        seq_parents[ci].resize(s.size(), -1);
        int32_t cur_parent = -1;
        for (size_t d = 0; d < s.size(); ++d) {
          seq_parents[ci][d] = cur_parent;
          if (d + 1 >= s.size()) break;
          uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                         static_cast<uint64_t>(static_cast<uint32_t>(s[d]));
          auto it = cand_pool.edge_to_node.find(key);
          if (it != cand_pool.edge_to_node.end()) {
            cur_parent = it->second;
          } else {
            if (cand_pool.nodes.size() >= cand_pool.cap) {
              cand_pool.nodes.resize(orig_nodes);
              for (uint64_t k : added_keys) cand_pool.edge_to_node.erase(k);
              return false;
            }
            int32_t nid = static_cast<int32_t>(cand_pool.nodes.size());
            CandTrieNode tn;
            tn.token_id = s[d];
            tn.parent = cur_parent;
            tn.depth = static_cast<uint32_t>(d);
            tn.is_reset = is_boundary_reset_token(s[d]) ? 1 : 0;
            if (cur_parent < 0) {
              tn.eng_prev[0] = engram_prev[0];
              tn.eng_prev[1] = engram_prev[1];
            } else {
              tn.eng_prev[0] = cand_pool.nodes[static_cast<size_t>(cur_parent)].eng_prev[1];
              tn.eng_prev[1] = cand_pool.nodes[static_cast<size_t>(cur_parent)].token_id;
            }
            cand_pool.nodes.push_back(tn);
            cand_pool.edge_to_node.emplace(key, nid);
            added_keys.push_back(key);
            new_by_depth[d].push_back(nid);
            cur_parent = nid;
          }
        }
      }
      return true;
    };

    auto eval_collected = [&](size_t c_begin, size_t c_end,
                              const std::vector<std::vector<int32_t>>& new_by_depth,
                              const std::vector<std::vector<int32_t>>& seq_parents) {
      for (uint32_t d = 0; d < max_cand_len; ++d) {
        if (!new_by_depth[d].empty()) {
          step_pool_nodes(cand_pool, new_by_depth[d].data(), new_by_depth[d].size(), d,
                          active_packs, /*use_main_kv=*/true);
        }
      }
      const size_t cnt = c_end - c_begin;
      if ((score_flags & SYV10_SCORE_EXACT) != 0) {
        const uint32_t V = h.vocab_size;
        std::unordered_map<int32_t, float> par_lse;
        std::vector<float> logits(V);
        auto get_lse = [&](int32_t par) -> float {
          auto it = par_lse.find(par);
          if (it != par_lse.end()) return it->second;
          const float* parent_h =
              (par < 0) ? last_hidden.data()
                        : (cand_pool.hidden_pool.data() + static_cast<size_t>(par) * D);
          compute_full_logits(parent_h, logits.data(), true);
          float ml = max_vec_f32(logits.data(), V);
          float lse = log_sum_exp_vec(logits.data(), V, ml);
          par_lse.emplace(par, lse);
          return lse;
        };
        for (size_t ci = 0; ci < cnt; ++ci) {
          const auto& s = seqs[c_begin + ci];
          if (s.empty()) {
            out_scores[c_begin + ci] = -1e9f;
            continue;
          }
          float cum = 0.0f;
          for (size_t d = 0; d < s.size(); ++d) {
            int32_t par = seq_parents[ci][d];
            const float* parent_h =
                (par < 0) ? last_hidden.data()
                          : (cand_pool.hidden_pool.data() + static_cast<size_t>(par) * D);
            float raw =
                dot_matrix_row(base->embed_tokens, static_cast<uint32_t>(s[d]), parent_h) + bias;
            cum += raw - get_lse(par);
          }
          if (length_norm) cum /= static_cast<float>(s.size());
          out_scores[c_begin + ci] = cum;
        }
        return;
      }

      // Fast O(1) self-normalized target dot products against cached parent hiddens
      for (size_t ci = 0; ci < cnt; ++ci) {
        const auto& s = seqs[c_begin + ci];
        if (s.empty()) {
          out_scores[c_begin + ci] = -1e9f;
          continue;
        }
        float cum = 0.0f;
        for (size_t d = 0; d < s.size(); ++d) {
          int32_t par = seq_parents[ci][d];
          const float* parent_h =
              (par < 0) ? last_hidden.data()
                        : (cand_pool.hidden_pool.data() + static_cast<size_t>(par) * D);
          cum += dot_matrix_row(base->embed_tokens, static_cast<uint32_t>(s[d]), parent_h) + bias;
        }
        if (length_norm) cum /= static_cast<float>(s.size());
        out_scores[c_begin + ci] = cum;
      }
    };

    std::vector<std::vector<int32_t>> new_by_depth;
    std::vector<std::vector<int32_t>> seq_parents;
    // Fast path: whole batch fits in persistent cand_pool (preserves cross-keystroke cache!)
    if (score_range(0, N, new_by_depth, seq_parents)) {
      eval_collected(0, N, new_by_depth, seq_parents);
      return SYV10_OK;
    }
    // Pool full from prior keystrokes: clear once and retry whole batch
    cand_pool.nodes.clear();
    cand_pool.edge_to_node.clear();
    if (score_range(0, N, new_by_depth, seq_parents)) {
      eval_collected(0, N, new_by_depth, seq_parents);
      return SYV10_OK;
    }

    // Bug #1 fix: chunked fallback when batch alone exceeds cand_pool.cap (>256 unique nodes)
    size_t pos_c = 0;
    while (pos_c < N) {
      cand_pool.nodes.clear();
      cand_pool.edge_to_node.clear();
      // Binary-search / greedy maximal chunk `[pos_c .. chunk_end)` that fits in cand_pool.cap
      size_t lo = pos_c + 1;
      size_t hi = N;
      size_t best = pos_c + 1;
      while (lo <= hi) {
        size_t mid = lo + (hi - lo) / 2;
        cand_pool.nodes.clear();
        cand_pool.edge_to_node.clear();
        if (score_range(pos_c, mid, new_by_depth, seq_parents)) {
          best = mid;
          lo = mid + 1;
        } else {
          hi = mid - 1;
        }
      }
      cand_pool.nodes.clear();
      cand_pool.edge_to_node.clear();
      if (!score_range(pos_c, best, new_by_depth, seq_parents)) {
        return SYV10_ERR_OOM;
      }
      eval_collected(pos_c, best, new_by_depth, seq_parents);
      pos_c = best;
    }
    return SYV10_OK;
  }
};

// ---------------------------------------------------------------------------
// Loader helpers
// ---------------------------------------------------------------------------

namespace {

syv10_status_t load_base_from_region(MappedRegion&& reg, uint32_t load_flags,
                                     syv10_base_t** out_base) {
  SybaseHeader hdr{};
  syv10_status_t st = verify_header_and_payload(reg, "SYBS", kSybaseHeaderSize, load_flags, hdr);
  if (st != SYV10_OK) return st;

  if (hdr.vocab_size != kVocabSize || hdr.d_model == 0 || hdr.n_layers == 0 || hdr.n_heads == 0 ||
      hdr.n_kv_heads == 0 || hdr.head_dim == 0 || (hdr.head_dim % 2u) != 0 ||
      hdr.d_model != hdr.n_heads * hdr.head_dim || (hdr.n_heads % hdr.n_kv_heads) != 0 ||
      hdr.shared_ffn_dim == 0 || (hdr.shared_ffn_dim % 32u) != 0 || hdr.pack_ffn_dim == 0 ||
      (hdr.pack_ffn_dim % 32u) != 0 || hdr.max_seq_len == 0 || hdr.mhc_streams == 0 ||
      hdr.mhc_streams > 16 || hdr.num_embedded_packs > 4 || (hdr.d_model % 32u) != 0 ||
      !std::isfinite(hdr.router_temperature) || hdr.router_temperature <= 0.0f) {
    return SYV10_ERR_FORMAT;
  }
  if ((hdr.flags & kBFlagUseBoundaryConv1d) != 0 && hdr.conv_kernel_size != 3u) {
    return SYV10_ERR_FORMAT;
  }
  if (hdr.engram_layer_mask != 0 &&
      (hdr.engram_num_buckets == 0 || hdr.engram_dim == 0 || hdr.engram_num_heads == 0 ||
       (hdr.engram_dim % hdr.engram_num_heads) != 0)) {
    return SYV10_ERR_FORMAT;
  }
  if (hdr.tok_offset > hdr.total_file_size || hdr.tok_size > hdr.total_file_size - hdr.tok_offset) {
    return SYV10_ERR_FORMAT;
  }

  std::unordered_map<std::string, TensorView> tmap;
  st = parse_tensor_directory(reg.view, hdr.total_file_size, hdr.tensor_dir_offset,
                              hdr.tensor_dir_bytes, hdr.num_tensors, tmap);
  if (st != SYV10_OK) return st;

  auto model = std::make_unique<syv10_base>();
  model->mmap = std::move(reg);
  model->hdr = hdr;
  model->kv_dim = hdr.n_kv_heads * hdr.head_dim;
  model->use_qk_norm = (hdr.flags & kBFlagUseQkNorm) != 0;
  model->use_value_residual = (hdr.flags & kBFlagUseValueResidual) != 0;
  model->use_boundary_conv1d = (hdr.flags & kBFlagUseBoundaryConv1d) != 0;
  model->qat_hadamard = (hdr.flags & kBFlagQatHadamard) != 0;

  if (!model->tokenizer.load(model->mmap.view + hdr.tok_offset, static_cast<size_t>(hdr.tok_size),
                             hdr.vocab_size)) {
    return SYV10_ERR_FORMAT;
  }

  if (!take_tensor(tmap, "embed_tokens", hdr.vocab_size, hdr.d_model, model->embed_tokens)) {
    return SYV10_ERR_FORMAT;
  }
  TensorView t;
  if (!take_tensor(tmap, "final_norm", hdr.d_model, 1, t, true)) return SYV10_ERR_FORMAT;
  model->final_norm = t.f32();

  model->layers.resize(hdr.n_layers);
  for (uint32_t l = 0; l < hdr.n_layers; ++l) {
    std::string lp = "L" + std::to_string(l);
    auto& lw = model->layers[l];
    if (!load_mhc(tmap, lp + ".mhc_a", hdr.d_model, hdr.mhc_streams, lw.mhc_attn)) {
      return SYV10_ERR_FORMAT;
    }
    if (!load_mhc(tmap, lp + ".mhc_f", hdr.d_model, hdr.mhc_streams, lw.mhc_ffn)) {
      return SYV10_ERR_FORMAT;
    }
    if (model->use_boundary_conv1d) {
      if (!take_tensor(tmap, lp + ".conv", hdr.d_model, hdr.conv_kernel_size, t, true)) {
        return SYV10_ERR_FORMAT;
      }
      lw.conv_w = t.f32();
    }
    if (!take_tensor(tmap, lp + ".attn_norm", hdr.d_model, 1, t, true)) return SYV10_ERR_FORMAT;
    lw.attn_norm = t.f32();
    if (!take_tensor(tmap, lp + ".attn.wq", hdr.d_model, hdr.d_model, lw.wq)) return SYV10_ERR_FORMAT;
    if (!take_tensor(tmap, lp + ".attn.wk", model->kv_dim, hdr.d_model, lw.wk)) return SYV10_ERR_FORMAT;
    if (!take_tensor(tmap, lp + ".attn.wv", model->kv_dim, hdr.d_model, lw.wv)) return SYV10_ERR_FORMAT;
    if (!take_tensor(tmap, lp + ".attn.wo", hdr.d_model, hdr.d_model, lw.wo)) return SYV10_ERR_FORMAT;
    if (model->use_qk_norm) {
      if (!take_tensor(tmap, lp + ".attn.q_norm", hdr.head_dim, 1, t, true)) return SYV10_ERR_FORMAT;
      lw.q_norm = t.f32();
      if (!take_tensor(tmap, lp + ".attn.k_norm", hdr.head_dim, 1, t, true)) return SYV10_ERR_FORMAT;
      lw.k_norm = t.f32();
    }
    if (model->use_value_residual && l > 0) {
      if (!take_tensor(tmap, lp + ".attn.v_res_alpha", 1, 1, t, true)) return SYV10_ERR_FORMAT;
      lw.v_res_alpha = t.f32()[0];
    }
    if (!take_tensor(tmap, lp + ".ffn_norm", hdr.d_model, 1, t, true)) return SYV10_ERR_FORMAT;
    lw.ffn_norm = t.f32();
    if (!load_swiglu(tmap, lp + ".sh_ffn", hdr.d_model, hdr.shared_ffn_dim, lw.shared_ffn)) {
      return SYV10_ERR_FORMAT;
    }
  }

  model->embedded_packs.resize(hdr.num_embedded_packs);
  for (uint32_t p = 0; p < hdr.num_embedded_packs; ++p) {
    char pname_buf[13];
    std::memcpy(pname_buf, hdr.embedded_pack_names[p], 12);
    pname_buf[12] = '\0';
    if (pname_buf[0] == '\0') return SYV10_ERR_FORMAT;
    if (!load_pack_weights(tmap, "P" + std::to_string(p) + ".", std::string(pname_buf), hdr.d_model,
                           hdr.n_layers, hdr.pack_ffn_dim, hdr.engram_layer_mask,
                           hdr.engram_num_buckets, hdr.engram_dim, hdr.engram_num_heads,
                           model->embedded_packs[p])) {
      return SYV10_ERR_FORMAT;
    }
  }

  const uint32_t half = hdr.head_dim / 2;
  model->rope_cos.resize(static_cast<size_t>(hdr.max_seq_len) * half);
  model->rope_sin.resize(static_cast<size_t>(hdr.max_seq_len) * half);
  for (uint32_t pos = 0; pos < hdr.max_seq_len; ++pos) {
    for (uint32_t i = 0; i < half; ++i) {
      double freq = 1.0 / std::pow(static_cast<double>(hdr.rope_theta),
                                   static_cast<double>(2 * i) / static_cast<double>(hdr.head_dim));
      double ang = static_cast<double>(pos) * freq;
      model->rope_cos[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::cos(ang));
      model->rope_sin[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::sin(ang));
    }
  }

  *out_base = model.release();
  return SYV10_OK;
}

syv10_status_t load_pack_from_region(MappedRegion&& reg, uint32_t load_flags,
                                     syv10_pack_t** out_pack) {
  SypackHeader hdr{};
  syv10_status_t st = verify_header_and_payload(reg, "SYPK", kSypackHeaderSize, load_flags, hdr);
  if (st != SYV10_OK) return st;
  hdr.pack_name[31] = '\0';
  if (hdr.pack_name[0] == '\0' || hdr.d_model == 0 || (hdr.d_model % 32u) != 0 ||
      hdr.n_layers == 0 || hdr.pack_ffn_dim == 0 || (hdr.pack_ffn_dim % 32u) != 0) {
    return SYV10_ERR_FORMAT;
  }
  if (hdr.engram_layer_mask != 0 &&
      (hdr.engram_num_buckets == 0 || hdr.engram_dim == 0 || hdr.engram_num_heads == 0 ||
       (hdr.engram_dim % hdr.engram_num_heads) != 0)) {
    return SYV10_ERR_FORMAT;
  }

  std::unordered_map<std::string, TensorView> tmap;
  st = parse_tensor_directory(reg.view, hdr.total_file_size, hdr.tensor_dir_offset,
                              hdr.tensor_dir_bytes, hdr.num_tensors, tmap);
  if (st != SYV10_OK) return st;

  auto pack = std::make_unique<syv10_pack>();
  pack->mmap = std::move(reg);
  pack->hdr = hdr;
  if (!load_pack_weights(tmap, "", std::string(hdr.pack_name), hdr.d_model, hdr.n_layers,
                         hdr.pack_ffn_dim, hdr.engram_layer_mask, hdr.engram_num_buckets,
                         hdr.engram_dim, hdr.engram_num_heads, pack->weights)) {
    return SYV10_ERR_FORMAT;
  }
  *out_pack = pack.release();
  return SYV10_OK;
}

syv10_status_t load_asr_from_region(MappedRegion&& reg, uint32_t load_flags,
                                    syv10_asr_t** out_asr) {
  SyasrHeader hdr{};
  syv10_status_t st = verify_header_and_payload(reg, "SYAS", kSyasrHeaderSize, load_flags, hdr);
  if (st != SYV10_OK) return st;
  if (hdr.d_model == 0 || (hdr.d_model % 32u) != 0 || hdr.n_layers == 0 ||
      hdr.audio_encoder_dim == 0 || hdr.num_tap_layers == 0 || hdr.num_tap_layers > 8 ||
      hdr.audio_projector_experts == 0) {
    return SYV10_ERR_FORMAT;
  }
  if ((hdr.flags & kAFlagHasSpeechFfn) != 0 &&
      (hdr.speech_pack_ffn_dim == 0 || (hdr.speech_pack_ffn_dim % 32u) != 0)) {
    return SYV10_ERR_FORMAT;
  }

  std::unordered_map<std::string, TensorView> tmap;
  st = parse_tensor_directory(reg.view, hdr.total_file_size, hdr.tensor_dir_offset,
                              hdr.tensor_dir_bytes, hdr.num_tensors, tmap);
  if (st != SYV10_OK) return st;

  auto asr = std::make_unique<syv10_asr>();
  asr->mmap = std::move(reg);
  asr->hdr = hdr;
  asr->has_speech_ffn = (hdr.flags & kAFlagHasSpeechFfn) != 0;
  asr->has_asr_ctrl_embeds = (hdr.flags & kAFlagHasAsrCtrlEmbeds) != 0;
  asr->has_attn_lora = (hdr.flags & kAFlagHasAttnLora) != 0;
  asr->has_ffn_lora = (hdr.flags & kAFlagHasFfnLora) != 0;

  TensorView t;
  asr->tap_norms.resize(hdr.num_tap_layers);
  for (uint32_t i = 0; i < hdr.num_tap_layers; ++i) {
    if (!take_tensor(tmap, "sa.tap_norm." + std::to_string(i), hdr.audio_encoder_dim, 1, t, true)) {
      return SYV10_ERR_FORMAT;
    }
    asr->tap_norms[i] = t.f32();
  }
  if (!take_tensor(tmap, "sa.fusion_logits", hdr.num_tap_layers, 1, t, true)) return SYV10_ERR_FORMAT;
  asr->fusion_logits = t.f32();
  if (!take_tensor(tmap, "sa.fusion_norm", hdr.audio_encoder_dim, 1, t, true)) return SYV10_ERR_FORMAT;
  asr->fusion_norm = t.f32();
  if (!take_tensor(tmap, "sa.proj_router", hdr.audio_projector_experts, hdr.audio_encoder_dim, t,
                   true)) {
    return SYV10_ERR_FORMAT;
  }
  asr->proj_router = t.f32();

  asr->experts.resize(hdr.audio_projector_experts);
  for (uint32_t e = 0; e < hdr.audio_projector_experts; ++e) {
    std::string ep = "sa.exp." + std::to_string(e);
    if (!take_tensor(tmap, ep + ".w_gate", hdr.audio_projector_ffn_dim, hdr.audio_encoder_dim,
                     asr->experts[e].w_gate)) {
      return SYV10_ERR_FORMAT;
    }
    if (!take_tensor(tmap, ep + ".w_up", hdr.audio_projector_ffn_dim, hdr.audio_encoder_dim,
                     asr->experts[e].w_up)) {
      return SYV10_ERR_FORMAT;
    }
    if (!take_tensor(tmap, ep + ".w_down", hdr.d_model, hdr.audio_projector_ffn_dim,
                     asr->experts[e].w_down)) {
      return SYV10_ERR_FORMAT;
    }
  }
  if (!take_tensor(tmap, "sa.out_norm", hdr.d_model, 1, t, true)) return SYV10_ERR_FORMAT;
  asr->out_norm = t.f32();
  if (!take_tensor(tmap, "sa.ctc_neck", hdr.d_model, hdr.d_model, asr->ctc_neck)) {
    return SYV10_ERR_FORMAT;
  }
  if (!take_tensor(tmap, "sa.ctc_phase_proj", 2 * hdr.d_model, hdr.d_model, asr->ctc_phase_proj)) {
    return SYV10_ERR_FORMAT;
  }
  if (!take_tensor(tmap, "sa.ctc_norm", hdr.d_model, 1, t, true)) return SYV10_ERR_FORMAT;
  asr->ctc_norm = t.f32();

  if (asr->has_asr_ctrl_embeds) {
    if (!take_tensor(tmap, "sa.asr_ctrl_embeds", 12, hdr.d_model, t, true)) return SYV10_ERR_FORMAT;
    asr->asr_ctrl_embeds = t.f32();
    if (!take_tensor(tmap, "sa.ctc_blank_bias", 1, 1, t, true)) return SYV10_ERR_FORMAT;
    asr->ctc_blank_bias = t.f32()[0];
  }

  if (asr->has_speech_ffn) {
    asr->speech_ffns.resize(hdr.n_layers);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
      if (!load_swiglu(tmap, "L" + std::to_string(l) + ".sp_ffn", hdr.d_model,
                       hdr.speech_pack_ffn_dim, asr->speech_ffns[l])) {
        return SYV10_ERR_FORMAT;
      }
    }
  }

  if (asr->has_attn_lora) {
    if (!take_tensor(tmap, "sa.lora_cfg", 4, 1, t, true)) return SYV10_ERR_FORMAT;
    const float* lcfg = t.f32();
    const uint32_t R = static_cast<uint32_t>(lcfg[0] + 0.5f);
    const float sc = lcfg[1];
    const uint32_t QD = static_cast<uint32_t>(lcfg[2] + 0.5f);
    const uint32_t KVD = static_cast<uint32_t>(lcfg[3] + 0.5f);
    if (R == 0 || QD == 0 || KVD == 0) return SYV10_ERR_FORMAT;
    asr->lora_rank = R;
    asr->lora_scale = sc;
    asr->lora_q_dim = QD;
    asr->lora_kv_dim = KVD;
    asr->attn_loras.resize(hdr.n_layers);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
      std::string lp = "L" + std::to_string(l) + ".lora.";
      auto& sl = asr->attn_loras[l];
      if (!take_tensor(tmap, lp + "qa", R, hdr.d_model, sl.qa) ||
          !take_tensor(tmap, lp + "qb", QD, R, sl.qb) ||
          !take_tensor(tmap, lp + "ka", R, hdr.d_model, sl.ka) ||
          !take_tensor(tmap, lp + "kb", KVD, R, sl.kb) ||
          !take_tensor(tmap, lp + "va", R, hdr.d_model, sl.va) ||
          !take_tensor(tmap, lp + "vb", KVD, R, sl.vb) ||
          !take_tensor(tmap, lp + "oa", R, QD, sl.oa) ||
          !take_tensor(tmap, lp + "ob", hdr.d_model, R, sl.ob)) {
        return SYV10_ERR_FORMAT;
      }
    }
  }

  if (asr->has_ffn_lora) {
    if (!take_tensor(tmap, "sa.ffn_lora_cfg", 4, 1, t, true)) return SYV10_ERR_FORMAT;
    const float* flcfg = t.f32();
    const uint32_t R = static_cast<uint32_t>(flcfg[0] + 0.5f);
    const float sc = flcfg[1];
    const uint32_t FFD = static_cast<uint32_t>(flcfg[2] + 0.5f);
    const uint32_t DM = static_cast<uint32_t>(flcfg[3] + 0.5f);
    if (R == 0 || FFD == 0 || DM != hdr.d_model) return SYV10_ERR_FORMAT;
    asr->ffn_lora_rank = R;
    asr->ffn_lora_scale = sc;
    asr->ffn_lora_ffn_dim = FFD;
    asr->ffn_loras.resize(hdr.n_layers);
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
      std::string lp = "L" + std::to_string(l) + ".fl.";
      auto& fl = asr->ffn_loras[l];
      if (!take_tensor(tmap, lp + "ga", R, hdr.d_model, fl.ga) ||
          !take_tensor(tmap, lp + "gb", FFD, R, fl.gb) ||
          !take_tensor(tmap, lp + "ua", R, hdr.d_model, fl.ua) ||
          !take_tensor(tmap, lp + "ub", FFD, R, fl.ub) ||
          !take_tensor(tmap, lp + "da", R, FFD, fl.da) ||
          !take_tensor(tmap, lp + "db", hdr.d_model, R, fl.db)) {
        return SYV10_ERR_FORMAT;
      }
    }
  }

  *out_asr = asr.release();
  return SYV10_OK;
}

syv10_status_t inspect_region(const MappedRegion& reg, syv10_base_info_t* out_info) {
  if (!out_info) return SYV10_ERR_INVALID_ARG;
  if (reg.view_size < 16) return SYV10_ERR_FORMAT;
  std::memset(out_info, 0, sizeof(*out_info));

  if (std::memcmp(reg.view, "SYBS", 4) == 0) {
    SybaseHeader h{};
    syv10_status_t st = verify_header_and_payload(reg, "SYBS", kSybaseHeaderSize, 0, h);
    if (st != SYV10_OK) return st;
    fill_base_info(h, *out_info);
    return SYV10_OK;
  }
  if (std::memcmp(reg.view, "SYPK", 4) == 0) {
    SypackHeader h{};
    syv10_status_t st = verify_header_and_payload(reg, "SYPK", kSypackHeaderSize, 0, h);
    if (st != SYV10_OK) return st;
    std::memcpy(out_info->format_magic, h.magic, 4);
    out_info->format_version = h.version;
    std::snprintf(out_info->tier, sizeof(out_info->tier), "%s", h.pack_name);
    out_info->capabilities =
        SYV10_CAP_IME | ((h.flags & kPFlagHasEngram) ? SYV10_CAP_ENGRAM : 0u) |
        ((h.qat_bits == 4) ? SYV10_CAP_Q4_G32 : 0u) | ((h.qat_bits == 3) ? SYV10_CAP_Q3_G32 : 0u) |
        ((h.flags & kPFlagQatHadamard) ? SYV10_CAP_HADAMARD : 0u);
    out_info->file_bytes = h.total_file_size;
    out_info->d_model = h.d_model;
    out_info->n_layers = h.n_layers;
    out_info->pack_ffn_dim = h.pack_ffn_dim;
    out_info->qat_bits = h.qat_bits;
    std::memcpy(out_info->arch_hash, h.base_arch_hash, 32);
    return SYV10_OK;
  }
  if (std::memcmp(reg.view, "SYAS", 4) == 0) {
    SyasrHeader h{};
    syv10_status_t st = verify_header_and_payload(reg, "SYAS", kSyasrHeaderSize, 0, h);
    if (st != SYV10_OK) return st;
    std::memcpy(out_info->format_magic, h.magic, 4);
    out_info->format_version = h.version;
    std::snprintf(out_info->tier, sizeof(out_info->tier), "syasr");
    out_info->capabilities = SYV10_CAP_ASR | ((h.flags & kAFlagHasAuxCtc) ? SYV10_CAP_AUX_CTC : 0u);
    out_info->file_bytes = h.total_file_size;
    out_info->d_model = h.d_model;
    out_info->n_layers = h.n_layers;
    out_info->qat_bits = h.qat_bits;
    std::memcpy(out_info->arch_hash, h.base_arch_hash, 32);
    return SYV10_OK;
  }
  if (std::memcmp(reg.view, "SYLM", 4) == 0 && reg.view_size >= 128) {
    uint32_t fields[10];
    std::memcpy(fields, reg.view + 4, sizeof(fields));
    std::memcpy(out_info->format_magic, "SYLM", 4);
    out_info->format_version = fields[0];
    std::snprintf(out_info->tier, sizeof(out_info->tier), "v9");
    out_info->capabilities = SYV10_CAP_IME | ((fields[8] & (1u << 3)) ? SYV10_CAP_Q4_G32 : 0u);
    out_info->file_bytes = reg.view_size;
    out_info->vocab_size = fields[1];
    out_info->d_model = fields[2];
    out_info->n_layers = fields[3];
    out_info->n_heads = fields[4];
    out_info->n_kv_heads = fields[5];
    out_info->head_dim = (fields[4] > 0) ? (fields[2] / fields[4]) : 0;
    out_info->shared_ffn_dim = fields[6];
    out_info->max_seq_len = fields[7];
    out_info->mhc_streams = 1;
    out_info->qat_bits = (fields[8] & (1u << 3)) ? 4u : 8u;
    const uint64_t kv_dim = static_cast<uint64_t>(out_info->n_kv_heads) * out_info->head_dim;
    out_info->est_active_ram_bytes =
        static_cast<uint64_t>(out_info->n_layers) * 256ULL * kv_dim * 2ULL * sizeof(uint16_t) +
        512ULL * 1024ULL;
    return SYV10_OK;
  }
  return SYV10_ERR_FORMAT;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public C ABI implementation
// ---------------------------------------------------------------------------

extern "C" {

SYV10_API syv10_status_t syv10_inspect_file_mmap(const char* path, syv10_base_info_t* out_info) {
  MappedRegion reg;
  syv10_status_t st = map_file_path(path, reg);
  if (st != SYV10_OK) return st;
  return inspect_region(reg, out_info);
}

SYV10_API syv10_status_t syv10_inspect_file_fd(int fd, uint64_t offset, uint64_t length,
                                               syv10_base_info_t* out_info) {
  MappedRegion reg;
  syv10_status_t st = map_file_fd(fd, offset, length, reg);
  if (st != SYV10_OK) return st;
  return inspect_region(reg, out_info);
}

SYV10_API syv10_status_t syv10_base_load_mmap(const char* path, uint32_t load_flags,
                                              syv10_base_t** out_base) {
  if (!out_base) return SYV10_ERR_INVALID_ARG;
  *out_base = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_path(path, reg);
  if (st != SYV10_OK) return st;
  return load_base_from_region(std::move(reg), load_flags, out_base);
}

SYV10_API syv10_status_t syv10_base_load_fd(int fd, uint64_t offset, uint64_t length,
                                            uint32_t load_flags, syv10_base_t** out_base) {
  if (!out_base) return SYV10_ERR_INVALID_ARG;
  *out_base = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_fd(fd, offset, length, reg);
  if (st != SYV10_OK) return st;
  return load_base_from_region(std::move(reg), load_flags, out_base);
}

SYV10_API void syv10_base_retain(const syv10_base_t* base) {
  if (base) base->refcount.fetch_add(1, std::memory_order_relaxed);
}

SYV10_API void syv10_base_release(const syv10_base_t* base) {
  if (!base) return;
  if (base->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete const_cast<syv10_base_t*>(base);
  }
}

SYV10_API void syv10_base_free(syv10_base_t* base) { syv10_base_release(base); }

SYV10_API syv10_status_t syv10_base_get_info(const syv10_base_t* base,
                                             syv10_base_info_t* out_info) {
  if (!base || !out_info) return SYV10_ERR_INVALID_ARG;
  fill_base_info(base->hdr, *out_info);
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_pack_load_mmap(const char* path, uint32_t load_flags,
                                              syv10_pack_t** out_pack) {
  if (!out_pack) return SYV10_ERR_INVALID_ARG;
  *out_pack = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_path(path, reg);
  if (st != SYV10_OK) return st;
  return load_pack_from_region(std::move(reg), load_flags, out_pack);
}

SYV10_API syv10_status_t syv10_pack_load_fd(int fd, uint64_t offset, uint64_t length,
                                            uint32_t load_flags, syv10_pack_t** out_pack) {
  if (!out_pack) return SYV10_ERR_INVALID_ARG;
  *out_pack = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_fd(fd, offset, length, reg);
  if (st != SYV10_OK) return st;
  return load_pack_from_region(std::move(reg), load_flags, out_pack);
}

SYV10_API void syv10_pack_retain(const syv10_pack_t* pack) {
  if (pack) pack->refcount.fetch_add(1, std::memory_order_relaxed);
}

SYV10_API void syv10_pack_release(const syv10_pack_t* pack) {
  if (!pack) return;
  if (pack->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete const_cast<syv10_pack_t*>(pack);
  }
}

SYV10_API void syv10_pack_free(syv10_pack_t* pack) { syv10_pack_release(pack); }

SYV10_API const char* syv10_pack_get_name(const syv10_pack_t* pack) {
  return pack ? pack->weights.name.c_str() : nullptr;
}

SYV10_API const uint8_t* syv10_pack_get_base_arch_hash(const syv10_pack_t* pack) {
  return pack ? pack->hdr.base_arch_hash : nullptr;
}

SYV10_API syv10_status_t syv10_asr_load_mmap(const char* path, uint32_t load_flags,
                                             syv10_asr_t** out_asr) {
  if (!out_asr) return SYV10_ERR_INVALID_ARG;
  *out_asr = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_path(path, reg);
  if (st != SYV10_OK) return st;
  return load_asr_from_region(std::move(reg), load_flags, out_asr);
}

SYV10_API syv10_status_t syv10_asr_load_fd(int fd, uint64_t offset, uint64_t length,
                                           uint32_t load_flags, syv10_asr_t** out_asr) {
  if (!out_asr) return SYV10_ERR_INVALID_ARG;
  *out_asr = nullptr;
  MappedRegion reg;
  syv10_status_t st = map_file_fd(fd, offset, length, reg);
  if (st != SYV10_OK) return st;
  return load_asr_from_region(std::move(reg), load_flags, out_asr);
}

SYV10_API void syv10_asr_retain(const syv10_asr_t* asr) {
  if (asr) asr->refcount.fetch_add(1, std::memory_order_relaxed);
}

SYV10_API void syv10_asr_release(const syv10_asr_t* asr) {
  if (!asr) return;
  if (asr->refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    delete const_cast<syv10_asr_t*>(asr);
  }
}

SYV10_API void syv10_asr_free(syv10_asr_t* asr) { syv10_asr_release(asr); }

SYV10_API const uint8_t* syv10_asr_get_base_arch_hash(const syv10_asr_t* asr) {
  return asr ? asr->hdr.base_arch_hash : nullptr;
}

SYV10_API syv10_session_t* syv10_session_create(const syv10_base_t* base) {
  if (!base) return nullptr;
  return new syv10_session(base);
}

SYV10_API void syv10_session_free(syv10_session_t* session) { delete session; }

SYV10_API void syv10_session_reset(syv10_session_t* session) {
  if (session) session->reset_state();
}

SYV10_API void syv10_session_trim_memory(syv10_session_t* session) {
  if (!session) return;
  session->reset_state();
  session->kv_cap = 0;
  session->k_cache.release();
  session->v_cache.release();
  session->main_conv_x.release();
  std::vector<uint8_t>().swap(session->main_reset_flags);
  std::vector<int32_t>().swap(session->main_eng_ids);
  std::vector<uint8_t>().swap(session->main_has_tid);
  session->main_hidden_hist.release();
  std::vector<int32_t>().swap(session->ctx_ids);
  session->cand_pool.release();
  session->pred_pool.release();
  session->tier3_pool.release();
  session->batch_scratch.release();
  std::vector<int32_t>().swap(session->tier3_cached_prompt_ids);
  std::vector<int32_t>().swap(session->tier3_last_prompt_ids);
  std::vector<std::vector<int32_t>>().swap(session->tier3_last_allowed);
  std::vector<syv10_hypothesis_t>().swap(session->tier3_last_hyps);
#if defined(__APPLE__)
  malloc_zone_pressure_relief(nullptr, 0);
#elif defined(__GLIBC__)
  malloc_trim(0);
#endif
}

SYV10_API syv10_status_t syv10_session_set_num_threads(syv10_session_t* session, int num_threads) {
  if (!session || num_threads < 0) return SYV10_ERR_INVALID_ARG;
  if (num_threads == 0) {
    session->num_threads = Syv10ThreadPool::default_threads();
  } else {
    session->num_threads = std::min<uint32_t>(static_cast<uint32_t>(num_threads),
                                              Syv10ThreadPool::kMaxThreads);
  }
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_session_mount_pack(syv10_session_t* session,
                                                  const syv10_pack_t* pack) {
  if (!session || !pack) return SYV10_ERR_INVALID_ARG;
  // Fail closed on architecture hash or dimension mismatch before mutating session state.
  if (std::memcmp(session->base->hdr.arch_hash, pack->hdr.base_arch_hash, 32) != 0) {
    return SYV10_ERR_ARCH_MISMATCH;
  }
  if (pack->hdr.d_model != session->base->hdr.d_model ||
      pack->hdr.n_layers != session->base->hdr.n_layers ||
      pack->hdr.pack_ffn_dim != session->base->hdr.pack_ffn_dim) {
    return SYV10_ERR_ARCH_MISMATCH;
  }
  for (const auto& ep : session->base->embedded_packs) {
    if (ep.name == pack->weights.name) return SYV10_ERR_PACK_EXISTS;
  }
  for (const auto* mp : session->mounted_packs) {
    if (mp->weights.name == pack->weights.name) return SYV10_ERR_PACK_EXISTS;
  }
  if (session->base->embedded_packs.size() + session->mounted_packs.size() >= 16) {
    return SYV10_ERR_OOM;
  }
  syv10_pack_retain(pack);
  session->mounted_packs.push_back(pack);
  session->reset_state();
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_session_unmount_pack(syv10_session_t* session,
                                                    const char* pack_name) {
  if (!session || !pack_name || !*pack_name) return SYV10_ERR_INVALID_ARG;
  for (auto it = session->mounted_packs.begin(); it != session->mounted_packs.end(); ++it) {
    if ((*it)->weights.name == pack_name) {
      syv10_pack_release(*it);
      session->mounted_packs.erase(it);
      session->reset_state();
      return SYV10_OK;
    }
  }
  return SYV10_ERR_PACK_NOT_FOUND;
}

SYV10_API syv10_status_t syv10_session_set_pack(syv10_session_t* session,
                                                const syv10_pack_t* pack, float prior_bias) {
  if (!session) return SYV10_ERR_INVALID_ARG;
  if (pack) {
    if (std::memcmp(session->base->hdr.arch_hash, pack->hdr.base_arch_hash, 32) != 0 ||
        pack->hdr.d_model != session->base->hdr.d_model ||
        pack->hdr.n_layers != session->base->hdr.n_layers ||
        pack->hdr.pack_ffn_dim != session->base->hdr.pack_ffn_dim) {
      return SYV10_ERR_ARCH_MISMATCH;
    }
    for (const auto& ep : session->base->embedded_packs) {
      if (ep.name == pack->weights.name) return SYV10_ERR_PACK_EXISTS;
    }
  }
  for (const auto* mp : session->mounted_packs) syv10_pack_release(mp);
  session->mounted_packs.clear();
  session->router_priors.clear();
  if (pack) {
    syv10_pack_retain(pack);
    session->mounted_packs.push_back(pack);
    if (prior_bias != 0.0f) session->router_priors[pack->weights.name] = prior_bias;
  }
  session->reset_state();
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_session_attach_asr(syv10_session_t* session,
                                                  const syv10_asr_t* asr) {
  if (!session || !asr) return SYV10_ERR_INVALID_ARG;
  if (std::memcmp(session->base->hdr.arch_hash, asr->hdr.base_arch_hash, 32) != 0 ||
      asr->hdr.d_model != session->base->hdr.d_model ||
      asr->hdr.n_layers != session->base->hdr.n_layers) {
    return SYV10_ERR_ARCH_MISMATCH;
  }
  if (asr->has_attn_lora) {
    const uint32_t expected_qd = session->base->hdr.n_heads * session->base->hdr.head_dim;
    if (asr->lora_q_dim != expected_qd || asr->lora_kv_dim != session->base->kv_dim) {
      return SYV10_ERR_ARCH_MISMATCH;
    }
  }
  if (asr->has_ffn_lora) {
    if (asr->ffn_lora_ffn_dim != session->base->hdr.shared_ffn_dim) {
      return SYV10_ERR_ARCH_MISMATCH;
    }
  }
  syv10_asr_retain(asr);
  if (session->asr) syv10_asr_release(session->asr);
  session->asr = asr;
  uint32_t max_lora_rank = 0;
  if (asr->has_attn_lora) max_lora_rank = std::max(max_lora_rank, asr->lora_rank);
  if (asr->has_ffn_lora) max_lora_rank = std::max(max_lora_rank, asr->ffn_lora_rank);
  if (max_lora_rank > 0 && session->lora_tmp.size() < max_lora_rank) {
    session->lora_tmp.resize(max_lora_rank);
  }
  // Ensure FFN scratch is wide enough for speech_pack_ffn_dim.
  const uint32_t sp_ff = asr->hdr.speech_pack_ffn_dim;
  if (session->ffn_gate.size() < sp_ff) {
    session->ffn_gate.resize(sp_ff);
    session->ffn_up.resize(sp_ff);
    session->ffn_rot.resize(sp_ff);
    session->ffn_qhi.resize(sp_ff);
    session->ffn_qlo.resize(sp_ff);
    session->ffn_xs.resize(sp_ff / 32);
  }
  return SYV10_OK;
}

SYV10_API void syv10_session_detach_asr(syv10_session_t* session) {
  if (!session || !session->asr) return;
  syv10_asr_release(session->asr);
  session->asr = nullptr;
  session->asr_mode = false;
}

SYV10_API void syv10_session_set_asr_mode(syv10_session_t* session, int enabled) {
  if (!session) return;
  session->asr_mode = (enabled != 0);
}

SYV10_API syv10_status_t syv10_session_set_allowed_packs(syv10_session_t* session,
                                                         const char* const* pack_names,
                                                         size_t count) {
  if (!session) return SYV10_ERR_INVALID_ARG;
  session->allowed_packs.clear();
  if (pack_names && count > 0) {
    session->allowed_packs.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      if (pack_names[i] && *pack_names[i]) session->allowed_packs.emplace_back(pack_names[i]);
    }
  }
  session->reset_state();
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_session_set_router_priors(syv10_session_t* session,
                                                         const syv10_router_prior_t* priors,
                                                         size_t count) {
  if (!session) return SYV10_ERR_INVALID_ARG;
  session->router_priors.clear();
  if (priors && count > 0) {
    for (size_t i = 0; i < count; ++i) {
      if (priors[i].pack_name && *priors[i].pack_name) {
        session->router_priors[priors[i].pack_name] = priors[i].bias;
      }
    }
  }
  session->reset_state();
  return SYV10_OK;
}

SYV10_API int syv10_tokenize(const syv10_base_t* base, const char* utf8_text, size_t byte_len,
                             int add_bos, int add_eos, int32_t* out_ids, size_t max_ids) {
  if (!base || (!utf8_text && byte_len > 0)) return SYV10_ERR_INVALID_ARG;
  std::string_view sv = utf8_text ? std::string_view(utf8_text, byte_len) : std::string_view();
  auto ids = base->tokenizer.encode(sv, add_bos != 0, add_eos != 0);
  if (out_ids && max_ids > 0) {
    size_t n = std::min(ids.size(), max_ids);
    std::memcpy(out_ids, ids.data(), sizeof(int32_t) * n);
  }
  return static_cast<int>(ids.size());
}

SYV10_API int syv10_detokenize(const syv10_base_t* base, const int32_t* ids, size_t count,
                               int skip_special, char* out_utf8, size_t max_bytes) {
  if (!base || (!ids && count > 0)) return SYV10_ERR_INVALID_ARG;
  std::string s = base->tokenizer.decode(ids, count, skip_special != 0);
  if (out_utf8 && max_bytes > 0) {
    copy_utf8_trunc(out_utf8, max_bytes, s);
  }
  return static_cast<int>(s.size());
}

SYV10_API syv10_status_t syv10_forward_tokens(syv10_session_t* session, const int32_t* token_ids,
                                              size_t seq_len, float* out_logits,
                                              int return_all_logits) {
  if (!session || !token_ids || seq_len == 0) return SYV10_ERR_INVALID_ARG;
  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

  const uint32_t D = session->base->hdr.d_model;
  const uint32_t V = session->base->hdr.vocab_size;
  for (size_t t = 0; t < seq_len; ++t) {
    int32_t tid = token_ids[t];
    if (tid < 0 || static_cast<uint32_t>(tid) >= V) return SYV10_ERR_INVALID_ARG;
  }

  // Batched causal GEMM prefill for IME multi-token forwards (amortizes weights across <=64 toks).
  if (!session->asr_mode && seq_len >= 2) {
    const uint32_t start_pos = session->kv_len;
    constexpr size_t kPrefillChunk = 64;
    for (size_t off = 0; off < seq_len; off += kPrefillChunk) {
      const size_t chunk = std::min(kPrefillChunk, seq_len - off);
      syv10_status_t st =
          session->step_causal_batch_main(token_ids + off, chunk, active_packs);
      if (st != SYV10_OK) return st;
    }
    if (out_logits) {
      if (return_all_logits) {
        const float* h_ptrs[8];
        float* l_ptrs[8];
        for (size_t off = 0; off < seq_len; off += 8) {
          const size_t nb = std::min<size_t>(8, seq_len - off);
          for (size_t b = 0; b < nb; ++b) {
            h_ptrs[b] =
                session->main_hidden_hist.data() + static_cast<size_t>(start_pos + off + b) * D;
            l_ptrs[b] = out_logits + (off + b) * static_cast<size_t>(V);
          }
          session->compute_full_logits_batch(h_ptrs, l_ptrs, nb, true);
        }
      } else {
        session->compute_full_logits(session->last_hidden.data(), out_logits, true);
      }
    }
    session->ctx_valid = false;
    session->invalidate_ephemeral_pools();
    return SYV10_OK;
  }

  std::vector<float> emb(D);
  for (size_t t = 0; t < seq_len; ++t) {
    int32_t tid = token_ids[t];
    if (session->asr_mode && session->asr && session->asr->has_asr_ctrl_embeds &&
        tid >= 4 && tid <= 15) {
      std::memcpy(emb.data(),
                  session->asr->asr_ctrl_embeds + static_cast<size_t>(tid - 4) * D,
                  sizeof(float) * D);
    } else {
      dequant_row(session->base->embed_tokens, static_cast<uint32_t>(tid), emb.data());
    }
    syv10_status_t st = session->step_single(emb.data(), tid, is_boundary_reset_token(tid), false,
                                             true, active_packs);
    if (st != SYV10_OK) return st;
    if (out_logits && return_all_logits) {
      session->compute_full_logits(session->last_hidden.data(),
                                   out_logits + t * static_cast<size_t>(V), true);
    }
  }
  if (out_logits && !return_all_logits) {
    session->compute_full_logits(session->last_hidden.data(), out_logits, true);
  }
  session->ctx_valid = false;
  session->invalidate_ephemeral_pools();
  return SYV10_OK;
}

SYV10_API syv10_status_t syv10_forward_embeds(syv10_session_t* session, const float* inputs_embeds,
                                              const int32_t* token_ids_for_engram,
                                              const uint8_t* boundary_reset_mask,
                                              const uint8_t* audio_frame_mask, size_t seq_len,
                                              float* out_logits, int return_all_logits) {
  if (!session || !inputs_embeds || seq_len == 0) return SYV10_ERR_INVALID_ARG;
  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);

  const uint32_t D = session->base->hdr.d_model;
  const uint32_t V = session->base->hdr.vocab_size;
  const bool has_tid = (token_ids_for_engram != nullptr);

  for (size_t t = 0; t < seq_len; ++t) {
    const int32_t etid = has_tid ? token_ids_for_engram[t] : 0;
    const bool is_reset = boundary_reset_mask ? (boundary_reset_mask[t] != 0) : false;
    const bool is_audio = audio_frame_mask ? (audio_frame_mask[t] != 0) : false;
    if (!is_audio && active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

    syv10_status_t st = session->step_single(inputs_embeds + t * static_cast<size_t>(D), etid,
                                             is_reset, is_audio, has_tid, active_packs);
    if (st != SYV10_OK) return st;
    if (out_logits && return_all_logits) {
      session->compute_full_logits(session->last_hidden.data(),
                                   out_logits + t * static_cast<size_t>(V), true);
    }
  }
  if (out_logits && !return_all_logits) {
    session->compute_full_logits(session->last_hidden.data(), out_logits, true);
  }
  session->ctx_valid = false;
  session->invalidate_ephemeral_pools();
  return SYV10_OK;
}

SYV10_API int syv10_session_set_context(syv10_session_t* session, const char* utf8_text,
                                        size_t byte_len) {
  if (!session || (!utf8_text && byte_len > 0)) return SYV10_ERR_INVALID_ARG;
  // IME typing API: strictly enforce asr_mode=false on both incremental and full paths.
  session->asr_mode = false;
  std::string_view sv = utf8_text ? std::string_view(utf8_text, byte_len) : std::string_view();
  auto ids = session->base->tokenizer.encode(sv, true, false);
  const uint32_t max_ctx =
      (session->base->hdr.max_seq_len > 64) ? (session->base->hdr.max_seq_len - 64) : 1;
  if (ids.size() > max_ctx) {
    ids.erase(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(ids.size() - max_ctx));
  }
  if (ids.empty()) ids.push_back(SYV10_BOS_ID);

  if (session->ctx_valid && session->kv_len == session->ctx_ids.size()) {
    size_t common = 0;
    const size_t min_len = std::min(session->ctx_ids.size(), ids.size());
    while (common < min_len && session->ctx_ids[common] == ids[common]) ++common;

    // Case 1: Exact context cache hit (0 work).
    if (common == ids.size() && common == session->ctx_ids.size()) {
      return static_cast<int>(ids.size());
    }

    // Case 2: Strict append — first try zero-compute cand_pool -> main KV promotion!
    if (common == session->ctx_ids.size() && common < ids.size()) {
      size_t start = common;
      if (session->cand_pool.valid && !session->cand_pool.nodes.empty()) {
        std::vector<int32_t> promoted;
        int32_t cur_parent = -1;
        for (size_t i = common; i < ids.size(); ++i) {
          uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                         static_cast<uint64_t>(static_cast<uint32_t>(ids[i]));
          auto it = session->cand_pool.edge_to_node.find(key);
          if (it == session->cand_pool.edge_to_node.end()) break;
          cur_parent = it->second;
          promoted.push_back(cur_parent);
        }
        if (!promoted.empty()) {
          const auto& h = session->base->hdr;
          const uint32_t L = h.n_layers;
          const uint32_t n_kv = h.n_kv_heads;
          const uint32_t hd = h.head_dim;
          const uint32_t KVD = session->base->kv_dim;
          const uint32_t D = h.d_model;
          const uint32_t orig_kv = session->kv_len;
          const uint32_t n_prom = static_cast<uint32_t>(promoted.size());
          const uint32_t pool_cap = session->cand_pool.cap;
          session->ensure_kv_capacity(orig_kv + n_prom);
          for (uint32_t k = 0; k < n_prom; ++k) {
            const int32_t nid = promoted[k];
            const uint32_t u = orig_kv + k;
            const auto& tn = session->cand_pool.nodes[static_cast<size_t>(nid)];
            for (uint32_t l = 0; l < L; ++l) {
              const uint16_t* k_src =
                  session->cand_pool.k_pool.data() + (static_cast<size_t>(l) * pool_cap + nid) * KVD;
              const uint16_t* v_src =
                  session->cand_pool.v_pool.data() + (static_cast<size_t>(l) * pool_cap + nid) * KVD;
              for (uint32_t kvh = 0; kvh < n_kv; ++kvh) {
                uint16_t* k_dst =
                    session->k_cache.data() +
                    ((static_cast<size_t>(l) * n_kv + kvh) * session->kv_cap + u) * hd;
                uint16_t* v_dst =
                    session->v_cache.data() +
                    ((static_cast<size_t>(l) * n_kv + kvh) * session->kv_cap + u) * hd;
                std::memcpy(k_dst, k_src + kvh * hd, sizeof(uint16_t) * hd);
                std::memcpy(v_dst, v_src + kvh * hd, sizeof(uint16_t) * hd);
              }
              if (session->base->use_boundary_conv1d) {
                std::memcpy(
                    session->main_conv_x.data() + (static_cast<size_t>(l) * session->kv_cap + u) * D,
                    session->cand_pool.conv_pool.data() +
                        (static_cast<size_t>(l) * pool_cap + nid) * D,
                    sizeof(uint16_t) * D);
              }
            }
            session->main_reset_flags[u] = tn.is_reset;
            session->main_eng_ids[u] = tn.token_id;
            session->main_has_tid[u] = 1;
            std::memcpy(session->main_hidden_hist.data() + static_cast<size_t>(u) * D,
                        session->cand_pool.hidden_pool.data() + static_cast<size_t>(nid) * D,
                        sizeof(float) * D);
            session->engram_prev[0] = session->engram_prev[1];
            session->engram_prev[1] = tn.token_id;
          }
          session->kv_len = orig_kv + n_prom;
          std::memcpy(session->last_hidden.data(),
                      session->main_hidden_hist.data() +
                          static_cast<size_t>(session->kv_len - 1) * D,
                      sizeof(float) * D);
          session->invalidate_ephemeral_pools();
          start = common + n_prom;
        }
      }
      if (start < ids.size()) {
        syv10_status_t st =
            syv10_forward_tokens(session, ids.data() + start, ids.size() - start, nullptr, 0);
        if (st != SYV10_OK) return st;
      }
      session->ctx_ids = std::move(ids);
      session->ctx_valid = true;
      return static_cast<int>(session->ctx_ids.size());
    }

    // Case 3: O(1) Backspace / mid-sentence edit rollback to longest common prefix `common > 0`!
    if (common > 0) {
      const uint32_t D = session->base->hdr.d_model;
      session->kv_len = static_cast<uint32_t>(common);
      int32_t e0 = 0, e1 = 0;
      int found = 0;
      for (size_t i = common; i > 0 && found < 2; --i) {
        if (session->main_has_tid[i - 1]) {
          if (found == 0) e1 = session->main_eng_ids[i - 1];
          else e0 = session->main_eng_ids[i - 1];
          ++found;
        }
      }
      session->engram_prev[0] = e0;
      session->engram_prev[1] = e1;
      std::memcpy(session->last_hidden.data(),
                  session->main_hidden_hist.data() + static_cast<size_t>(common - 1) * D,
                  sizeof(float) * D);
      session->invalidate_ephemeral_pools();
      if (common < ids.size()) {
        syv10_status_t st =
            syv10_forward_tokens(session, ids.data() + common, ids.size() - common, nullptr, 0);
        if (st != SYV10_OK) return st;
      }
      session->ctx_ids = std::move(ids);
      session->ctx_valid = true;
      return static_cast<int>(session->ctx_ids.size());
    }
  }

  // Case 4: Cold context prefill via batched causal GEMM.
  session->reset_state();
  syv10_status_t st = syv10_forward_tokens(session, ids.data(), ids.size(), nullptr, 0);
  if (st != SYV10_OK) return st;
  session->ctx_ids = std::move(ids);
  session->ctx_valid = true;
  return static_cast<int>(session->ctx_ids.size());
}

SYV10_API syv10_status_t syv10_score_candidates_ex(syv10_session_t* session,
                                                   const char* const* candidates_utf8,
                                                   size_t candidate_count, float* out_scores,
                                                   int length_norm, uint32_t score_flags) {
  if (!session || (!candidates_utf8 && candidate_count > 0) || (!out_scores && candidate_count > 0)) {
    return SYV10_ERR_INVALID_ARG;
  }
  if (candidate_count == 0) return SYV10_OK;
  if (session->kv_len == 0) {
    int n = syv10_session_set_context(session, "", 0);
    if (n < 0) return static_cast<syv10_status_t>(n);
  }
  std::vector<std::vector<int32_t>> seqs(candidate_count);
  for (size_t i = 0; i < candidate_count; ++i) {
    const char* s = candidates_utf8[i] ? candidates_utf8[i] : "";
    seqs[i] = session->base->tokenizer.encode(std::string_view(s), false, false);
  }
  return session->score_token_seqs_from_current_kv(seqs, out_scores, length_norm, score_flags);
}

SYV10_API syv10_status_t syv10_score_candidates(syv10_session_t* session,
                                                const char* const* candidates_utf8,
                                                size_t candidate_count, float* out_scores,
                                                int length_norm) {
  return syv10_score_candidates_ex(session, candidates_utf8, candidate_count, out_scores,
                                   length_norm, SYV10_SCORE_SELF_NORM);
}

SYV10_API syv10_status_t syv10_score_ime_phonetic(syv10_session_t* session,
                                                  const char* context_utf8, size_t context_len,
                                                  int is_jyutping, const char* const* syllables,
                                                  size_t syllable_count,
                                                  const char* const* candidates_utf8,
                                                  size_t candidate_count, float* out_scores,
                                                  int length_norm) {
  if (!session || (!candidates_utf8 && candidate_count > 0) || (!out_scores && candidate_count > 0) ||
      (!context_utf8 && context_len > 0)) {
    return SYV10_ERR_INVALID_ARG;
  }
  if (candidate_count == 0) return SYV10_OK;

  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

  std::vector<int32_t> syl_ids;
  const auto& syl_map = is_jyutping ? session->base->tokenizer.jyutping_to_id
                                    : session->base->tokenizer.pinyin_to_id;
  for (size_t i = 0; i < syllable_count; ++i) {
    if (!syllables || !syllables[i]) continue;
    std::string lower(syllables[i]);
    for (char& ch : lower) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    auto it = syl_map.find(lower);
    if (it != syl_map.end()) {
      syl_ids.push_back(it->second);
    } else {
      auto fb = session->base->tokenizer.encode(lower, false, false);
      syl_ids.insert(syl_ids.end(), fb.begin(), fb.end());
    }
  }

  std::vector<std::vector<int32_t>> seqs(candidate_count);
  size_t max_cand = 0;
  for (size_t i = 0; i < candidate_count; ++i) {
    const char* s = candidates_utf8[i] ? candidates_utf8[i] : "";
    seqs[i] = session->base->tokenizer.encode(std::string_view(s), false, false);
    if (seqs[i].size() > max_cand) max_cand = seqs[i].size();
  }

  std::vector<int32_t> ctx_toks;
  if (context_utf8 && context_len > 0) {
    ctx_toks = session->base->tokenizer.encode(std::string_view(context_utf8, context_len), false,
                                               false);
  }
  const auto& h = session->base->hdr;
  const size_t overhead = 4 + syl_ids.size() + max_cand;
  if (overhead > h.max_seq_len) return SYV10_ERR_SEQ_LIMIT;
  const size_t max_ctx_toks = h.max_seq_len - overhead;
  if (ctx_toks.size() > max_ctx_toks) {
    ctx_toks.erase(ctx_toks.begin(),
                   ctx_toks.begin() + static_cast<ptrdiff_t>(ctx_toks.size() - max_ctx_toks));
  }

  std::vector<int32_t> prefix;
  prefix.reserve(4 + ctx_toks.size() + syl_ids.size());
  prefix.push_back(SYV10_BOS_ID);
  prefix.push_back(SYV10_IME_CTX_ID);
  prefix.insert(prefix.end(), ctx_toks.begin(), ctx_toks.end());
  prefix.push_back(is_jyutping ? SYV10_IME_JP_ID : SYV10_IME_PY_ID);
  prefix.insert(prefix.end(), syl_ids.begin(), syl_ids.end());
  prefix.push_back(SYV10_IME_HZ_ID);

  // Zero-alloc reuse of session->tier3_pool (main KV & cand_pool remain completely untouched!).
  const uint32_t P = static_cast<uint32_t>(prefix.size());
  const uint32_t D = h.d_model;
  const uint32_t min_cap = std::max<uint32_t>(
      syv10_session::kMaxTier3PoolNodes,
      P + std::max<uint32_t>(syv10_session::kMaxCandCacheNodes, static_cast<uint32_t>(max_cand) + 8u));
  auto& pool = session->tier3_pool;
  pool.ensure_capacity(min_cap, h.n_layers, session->base->kv_dim, D,
                       session->base->use_boundary_conv1d);
  session->tier3_cache_valid = false;
  session->tier3_cached_prompt_ids.clear();
  pool.invalidate();

  std::vector<int32_t> pref_slots(P);
  for (uint32_t u = 0; u < P; ++u) {
    syv10_session::CandTrieNode tn;
    tn.token_id = prefix[u];
    tn.parent = (u == 0) ? -1 : static_cast<int32_t>(u - 1);
    tn.depth = u;
    tn.is_reset = is_boundary_reset_token(prefix[u]) ? 1 : 0;
    if (u == 0) {
      tn.eng_prev[0] = 0;
      tn.eng_prev[1] = 0;
    } else {
      tn.eng_prev[0] = pool.nodes[u - 1].eng_prev[1];
      tn.eng_prev[1] = pool.nodes[u - 1].token_id;
    }
    pool.nodes.push_back(tn);
    pref_slots[u] = static_cast<int32_t>(u);
  }
  constexpr uint32_t kPrefillChunk = 64;
  for (uint32_t off = 0; off < P; off += kPrefillChunk) {
    uint32_t chunk = std::min(kPrefillChunk, P - off);
    session->step_causal_batch_pool(pool, pref_slots.data() + off, chunk, off, active_packs);
  }

  const int32_t root_node = static_cast<int32_t>(P - 1);
  const float bias = h.lm_head_bias;
  auto build_range = [&](size_t c_begin, size_t c_end,
                         std::vector<std::vector<int32_t>>& new_by_depth,
                         std::vector<std::vector<int32_t>>& seq_parents) -> bool {
    const size_t cnt = c_end - c_begin;
    new_by_depth.assign(max_cand, {});
    seq_parents.resize(cnt);
    pool.nodes.resize(P);
    pool.edge_to_node.clear();
    for (size_t ci = 0; ci < cnt; ++ci) {
      const auto& s = seqs[c_begin + ci];
      seq_parents[ci].resize(s.size(), root_node);
      int32_t cur_parent = root_node;
      for (size_t d = 0; d < s.size(); ++d) {
        seq_parents[ci][d] = cur_parent;
        if (d + 1 >= s.size()) break;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                       static_cast<uint64_t>(static_cast<uint32_t>(s[d]));
        auto it = pool.edge_to_node.find(key);
        if (it != pool.edge_to_node.end()) {
          cur_parent = it->second;
        } else {
          if (pool.nodes.size() >= pool.cap) return false;
          int32_t nid = static_cast<int32_t>(pool.nodes.size());
          syv10_session::CandTrieNode tn;
          tn.token_id = s[d];
          tn.parent = cur_parent;
          tn.depth = P + static_cast<uint32_t>(d);
          tn.is_reset = is_boundary_reset_token(s[d]) ? 1 : 0;
          tn.eng_prev[0] = pool.nodes[static_cast<size_t>(cur_parent)].eng_prev[1];
          tn.eng_prev[1] = pool.nodes[static_cast<size_t>(cur_parent)].token_id;
          pool.nodes.push_back(tn);
          pool.edge_to_node.emplace(key, nid);
          new_by_depth[d].push_back(nid);
          cur_parent = nid;
        }
      }
    }
    return true;
  };
  auto eval_range = [&](size_t c_begin, size_t c_end,
                        const std::vector<std::vector<int32_t>>& new_by_depth,
                        const std::vector<std::vector<int32_t>>& seq_parents) {
    for (size_t d = 0; d < max_cand; ++d) {
      if (!new_by_depth[d].empty()) {
        session->step_pool_nodes(pool, new_by_depth[d].data(), new_by_depth[d].size(),
                                 P + static_cast<uint32_t>(d), active_packs, /*use_main_kv=*/false);
      }
    }
    const size_t cnt = c_end - c_begin;
    for (size_t ci = 0; ci < cnt; ++ci) {
      const auto& s = seqs[c_begin + ci];
      if (s.empty()) {
        out_scores[c_begin + ci] = -1e9f;
        continue;
      }
      float cum = 0.0f;
      for (size_t d = 0; d < s.size(); ++d) {
        const float* ph = pool.hidden_pool.data() + static_cast<size_t>(seq_parents[ci][d]) * D;
        cum += dot_matrix_row(session->base->embed_tokens, static_cast<uint32_t>(s[d]), ph) + bias;
      }
      if (length_norm) cum /= static_cast<float>(s.size());
      out_scores[c_begin + ci] = cum;
    }
  };

  std::vector<std::vector<int32_t>> new_by_depth;
  std::vector<std::vector<int32_t>> seq_parents;
  if (build_range(0, candidate_count, new_by_depth, seq_parents)) {
    eval_range(0, candidate_count, new_by_depth, seq_parents);
    return SYV10_OK;
  }
  size_t pos_c = 0;
  while (pos_c < candidate_count) {
    size_t lo = pos_c + 1;
    size_t hi = candidate_count;
    size_t best = pos_c + 1;
    while (lo <= hi) {
      size_t mid = lo + (hi - lo) / 2;
      if (build_range(pos_c, mid, new_by_depth, seq_parents)) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (!build_range(pos_c, best, new_by_depth, seq_parents)) return SYV10_ERR_OOM;
    eval_range(pos_c, best, new_by_depth, seq_parents);
    pos_c = best;
  }
  return SYV10_OK;
}

static int predict_next_from_pool_anchor(syv10_session_t* session, int32_t anchor_node,
                                         uint32_t anchor_depth, const float* anchor_hidden,
                                         const int32_t anchor_eng_prev[2], int beam_width,
                                         int max_steps, int top_k,
                                         syv10_prediction_t* out_preds) {
  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

  beam_width = std::clamp(beam_width, 1, 8);
  max_steps = std::clamp(max_steps, 1, 8);
  const auto& h = session->base->hdr;
  const uint32_t V = h.vocab_size;
  const uint32_t D = h.d_model;

  std::vector<float> logits(V);
  session->compute_full_logits(anchor_hidden, logits.data(), true);

  const float max_all = max_vec_f32(logits.data(), V);
  const float lse = log_sum_exp_vec(logits.data(), V, max_all);

  struct Beam {
    std::vector<int32_t> toks;
    float score = 0.0f;
    int32_t pool_slot = -1;
  };
  std::vector<std::pair<float, int32_t>> cands;
  cands.reserve(kPhoneticStart - kByteOffset);
  for (uint32_t v = kByteOffset; v < kPhoneticStart; ++v) {
    cands.emplace_back(logits[v] - lse, static_cast<int32_t>(v));
  }
  size_t k1 = std::min<size_t>(static_cast<size_t>(std::max(top_k, beam_width)), cands.size());
  std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k1), cands.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });

  std::vector<Beam> results;
  results.reserve(k1 + static_cast<size_t>(beam_width * max_steps));
  for (size_t i = 0; i < k1; ++i) {
    results.push_back({{cands[i].second}, cands[i].first, -1});
  }

  // Zero-copy batched beam extension inside pred_pool (reuses main KV without cloning it!).
  const uint32_t max_needed =
      static_cast<uint32_t>(session->pred_pool.nodes.size()) +
      static_cast<uint32_t>(beam_width * max_steps);
  if (max_steps > 1 &&
      session->kv_len + anchor_depth + static_cast<uint32_t>(max_steps) <= h.max_seq_len) {
    session->pred_pool.ensure_capacity(std::max(syv10_session::kMaxPredPoolNodes, max_needed),
                                       h.n_layers, session->base->kv_dim, D,
                                       session->base->use_boundary_conv1d);
    size_t n_ext = std::min<size_t>(static_cast<size_t>(beam_width), results.size());
    std::vector<Beam> active_beams(results.begin(), results.begin() + static_cast<ptrdiff_t>(n_ext));
    std::vector<int32_t> batch_slots;
    batch_slots.reserve(n_ext);
    std::vector<float> batch_logits(n_ext * static_cast<size_t>(V));

    for (int step = 1; step < max_steps; ++step) {
      batch_slots.clear();
      const uint32_t cur_depth = anchor_depth + static_cast<uint32_t>(step - 1);
      for (size_t b = 0; b < active_beams.size(); ++b) {
        if (session->pred_pool.nodes.size() >= session->pred_pool.cap) break;
        int32_t par = (step == 1) ? anchor_node : active_beams[b].pool_slot;
        int32_t tid = active_beams[b].toks.back();
        int32_t nid = static_cast<int32_t>(session->pred_pool.nodes.size());
        syv10_session::CandTrieNode tn;
        tn.token_id = tid;
        tn.parent = par;
        tn.depth = cur_depth;
        tn.is_reset = is_boundary_reset_token(tid) ? 1 : 0;
        if (par < 0) {
          tn.eng_prev[0] = anchor_eng_prev[0];
          tn.eng_prev[1] = anchor_eng_prev[1];
        } else {
          tn.eng_prev[0] = session->pred_pool.nodes[static_cast<size_t>(par)].eng_prev[1];
          tn.eng_prev[1] = session->pred_pool.nodes[static_cast<size_t>(par)].token_id;
        }
        session->pred_pool.nodes.push_back(tn);
        active_beams[b].pool_slot = nid;
        batch_slots.push_back(nid);
      }
      if (batch_slots.empty()) break;

      // Advance ALL surviving beams in ONE batched Trie-GEMM pass!
      session->step_pool_nodes(session->pred_pool, batch_slots.data(), batch_slots.size(),
                               cur_depth, active_packs, /*use_main_kv=*/true);

      // Compute full LM-head logits for ALL beams in ONE streaming pass over embed_tokens!
      const size_t nb = batch_slots.size();
      const float* h_ptrs[8];
      float* l_ptrs[8];
      for (size_t b = 0; b < nb; ++b) {
        h_ptrs[b] =
            session->pred_pool.hidden_pool.data() + static_cast<size_t>(batch_slots[b]) * D;
        l_ptrs[b] = batch_logits.data() + b * static_cast<size_t>(V);
      }
      session->compute_full_logits_batch(h_ptrs, l_ptrs, nb, true);

      std::vector<Beam> next_beams;
      next_beams.reserve(nb);
      for (size_t b = 0; b < nb; ++b) {
        const float* lg = l_ptrs[b];
        float ml = -1e30f;
        int32_t best_id = -1;
        for (uint32_t v = kByteOffset; v < kPhoneticStart; ++v) {
          if (lg[v] > ml) {
            ml = lg[v];
            best_id = static_cast<int32_t>(v);
          }
        }
        if (best_id < 0) continue;
        float ma = max_vec_f32(lg, V);
        float lp = lg[best_id] - log_sum_exp_vec(lg, V, ma);
        Beam nb_state = active_beams[b];
        nb_state.toks.push_back(best_id);
        nb_state.score += lp;
        results.push_back(nb_state);
        next_beams.push_back(std::move(nb_state));
      }
      if (next_beams.empty()) break;
      active_beams = std::move(next_beams);
    }
  }

  std::sort(results.begin(), results.end(), [](const Beam& a, const Beam& b) {
    return (a.score / static_cast<float>(a.toks.size())) >
           (b.score / static_cast<float>(b.toks.size()));
  });

  int written = 0;
  for (const auto& r : results) {
    if (written >= top_k) break;
    std::string txt = session->base->tokenizer.decode(r.toks.data(), r.toks.size(), true);
    if (txt.empty() || txt.size() >= sizeof(out_preds[written].text)) continue;
    bool dup = false;
    for (int j = 0; j < written; ++j) {
      if (txt == out_preds[j].text) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    copy_utf8_trunc(out_preds[written].text, sizeof(out_preds[written].text), txt);
    out_preds[written].score = r.score;
    ++written;
  }
  return written;
}

SYV10_API int syv10_predict_next(syv10_session_t* session, int beam_width, int max_steps, int top_k,
                                 syv10_prediction_t* out_preds) {
  if (!session || !out_preds || top_k <= 0) return SYV10_ERR_INVALID_ARG;
  if (beam_width <= 0) beam_width = 4;
  if (max_steps <= 0) max_steps = 1;
  if (session->kv_len == 0) {
    int n = syv10_session_set_context(session, "", 0);
    if (n < 0) return n;
  }
  session->pred_pool.invalidate();
  return predict_next_from_pool_anchor(session, /*anchor_node=*/-1, /*anchor_depth=*/0,
                                       session->last_hidden.data(), session->engram_prev,
                                       beam_width, max_steps, top_k, out_preds);
}

SYV10_API int syv10_complete_prefix(syv10_session_t* session, const char* prefix_utf8,
                                    size_t prefix_len, int max_steps, int top_k,
                                    syv10_prediction_t* out_preds) {
  if (!session || !out_preds || top_k <= 0 || (!prefix_utf8 && prefix_len > 0)) {
    return SYV10_ERR_INVALID_ARG;
  }
  if (!prefix_utf8 || prefix_len == 0) {
    return syv10_predict_next(session, 4, max_steps, top_k, out_preds);
  }
  if (session->kv_len == 0) {
    int n = syv10_session_set_context(session, "", 0);
    if (n < 0) return n;
  }
  auto ptoks =
      session->base->tokenizer.encode(std::string_view(prefix_utf8, prefix_len), false, false);
  if (ptoks.empty()) return 0;

  const auto& h = session->base->hdr;
  if (session->kv_len + static_cast<uint32_t>(ptoks.size()) +
          static_cast<uint32_t>(std::max(max_steps, 1)) >
      h.max_seq_len) {
    return SYV10_ERR_SEQ_LIMIT;
  }
  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return SYV10_ERR_NO_ACTIVE_PACK;

  // Step prefix tokens directly in pred_pool on top of main KV (zero context KV copy!).
  const uint32_t need_cap = static_cast<uint32_t>(ptoks.size()) + 4u * static_cast<uint32_t>(std::max(max_steps, 1)) + 8u;
  session->pred_pool.ensure_capacity(std::max(syv10_session::kMaxPredPoolNodes, need_cap),
                                     h.n_layers, session->base->kv_dim, h.d_model,
                                     session->base->use_boundary_conv1d);
  session->pred_pool.invalidate();

  int32_t cur_par = -1;
  for (size_t i = 0; i < ptoks.size(); ++i) {
    int32_t nid = static_cast<int32_t>(session->pred_pool.nodes.size());
    syv10_session::CandTrieNode tn;
    tn.token_id = ptoks[i];
    tn.parent = cur_par;
    tn.depth = static_cast<uint32_t>(i);
    tn.is_reset = is_boundary_reset_token(ptoks[i]) ? 1 : 0;
    if (cur_par < 0) {
      tn.eng_prev[0] = session->engram_prev[0];
      tn.eng_prev[1] = session->engram_prev[1];
    } else {
      tn.eng_prev[0] = session->pred_pool.nodes[static_cast<size_t>(cur_par)].eng_prev[1];
      tn.eng_prev[1] = session->pred_pool.nodes[static_cast<size_t>(cur_par)].token_id;
    }
    session->pred_pool.nodes.push_back(tn);
    session->step_pool_nodes(session->pred_pool, &nid, 1, static_cast<uint32_t>(i), active_packs,
                             /*use_main_kv=*/true);
    cur_par = nid;
  }

  const float* anchor_h =
      session->pred_pool.hidden_pool.data() + static_cast<size_t>(cur_par) * h.d_model;
  int n = predict_next_from_pool_anchor(session, cur_par, static_cast<uint32_t>(ptoks.size()),
                                        anchor_h, session->engram_prev, 4, max_steps, top_k,
                                        out_preds);
  if (n <= 0) return n;
  std::string pref(prefix_utf8, prefix_len);
  for (int i = 0; i < n; ++i) {
    std::string combined = pref + out_preds[i].text;
    copy_utf8_trunc(out_preds[i].text, sizeof(out_preds[i].text), combined);
  }
  return n;
}

static bool parse_allowed_char_ids(const UnifiedTokenizer& tok, const char* raw,
                                   const float* penalties,
                                   std::vector<std::pair<int32_t, float>>& out) {
  out.clear();
  if (!raw || raw[0] == '\0') return false;
  const uint8_t* p = reinterpret_cast<const uint8_t*>(raw);
  const size_t n = std::strlen(raw);
  std::unordered_map<int32_t, float> best_pen;
  size_t cp_idx = 0;
  for (size_t i = 0; i < n;) {
    uint8_t b0 = p[i];
    size_t clen = 1;
    if ((b0 & 0xE0u) == 0xC0u) clen = 2;
    else if ((b0 & 0xF0u) == 0xE0u) clen = 3;
    else if ((b0 & 0xF8u) == 0xF0u) clen = 4;
    if (i + clen <= n) {
      int32_t tid = -1;
      if (clen == 1 && b0 < 0x80u) {
        std::string_view ch(raw + i, 1);
        auto ait = tok.ascii_trie.find(ch);
        tid = (ait != tok.ascii_trie.end()) ? ait->second
                                            : static_cast<int32_t>(kByteOffset + b0);
      } else {
        std::string_view ch(raw + i, clen);
        auto uit = tok.unicode_char_to_id.find(ch);
        if (uit != tok.unicode_char_to_id.end()) tid = uit->second;
      }
      if (tid >= 0) {
        float pen = penalties ? penalties[cp_idx] : 0.0f;
        auto bit = best_pen.find(tid);
        if (bit == best_pen.end() || pen > bit->second) best_pen[tid] = pen;
      }
    }
    i += clen;
    ++cp_idx;
  }
  if (best_pen.empty()) return false;
  out.reserve(best_pen.size());
  for (const auto& kv : best_pen) out.emplace_back(kv.first, kv.second);
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  return true;
}

SYV10_API int syv10_generate_from_phonetic(syv10_session_t* session, int is_jyutping,
                                           const char* const* syllables,
                                           const char* const* allowed_chars_utf8,
                                           size_t syllable_count, int beam_width, int top_k,
                                           syv10_hypothesis_t* out_hyps) {
  if (!session || !syllables || !allowed_chars_utf8 || !out_hyps) return 0;
  if (syllable_count == 0 || top_k <= 0) return 0;
  if (session->kv_len == 0) {
    if (syv10_session_set_context(session, "", 0) < 0) return 0;
  }

  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return 0;

  const auto& tok = session->base->tokenizer;
  const auto& h = session->base->hdr;
  beam_width = std::clamp(beam_width, 1, 8);
  top_k = std::clamp(top_k, 1, beam_width);

  // Auto-detect Cantonese <ime_jp> vs Mandarin <ime_py> when is_jyutping < 0.
  bool use_jp = (is_jyutping > 0);
  if (is_jyutping < 0) {
    bool has_yue = false;
    for (const auto* pk : active_packs) {
      if (pk->name == "yue") has_yue = true;
    }
    if (has_yue) {
      if (active_packs.size() == 1) {
        use_jp = true;
      } else {
        for (size_t s = 0; s < syllable_count; ++s) {
          if (!syllables[s]) continue;
          std::string lo(syllables[s]);
          for (char& ch : lo) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
          }
          if (tok.jyutping_to_id.count(lo) && !tok.pinyin_to_id.count(lo)) {
            use_jp = true;
            break;
          }
        }
      }
    }
  }

  // Build native v10 phonetic prompt: <bos><ime_ctx>ctx_toks<ime_py|ime_jp>syl_1..syl_n<ime_hz>
  std::vector<int32_t> syl_ids;
  syl_ids.reserve(syllable_count);
  const auto& syl_map = use_jp ? tok.jyutping_to_id : tok.pinyin_to_id;
  for (size_t s = 0; s < syllable_count; ++s) {
    if (!syllables[s] || syllables[s][0] == '\0') return 0;
    std::string lo(syllables[s]);
    for (char& ch : lo) {
      if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    }
    auto it = syl_map.find(lo);
    if (it != syl_map.end()) {
      syl_ids.push_back(it->second);
    } else {
      auto fb = tok.encode(lo, false, false);
      if (fb.empty()) return 0;
      syl_ids.insert(syl_ids.end(), fb.begin(), fb.end());
    }
  }

  // Bound context slice so prompt + syllable_count fits strictly inside max_seq_len.
  const size_t fixed_len = 4 + syl_ids.size() + syllable_count;
  if (fixed_len > h.max_seq_len) return 0;
  const size_t max_ctx_slice = h.max_seq_len - fixed_len;
  size_t ctx_start = (!session->ctx_ids.empty() && session->ctx_ids[0] == SYV10_BOS_ID) ? 1 : 0;
  size_t ctx_avail = (session->ctx_ids.size() > ctx_start) ? (session->ctx_ids.size() - ctx_start) : 0;
  if (ctx_avail > max_ctx_slice) {
    ctx_start += (ctx_avail - max_ctx_slice);
    ctx_avail = max_ctx_slice;
  }

  std::vector<int32_t> prompt_ids;
  prompt_ids.reserve(4 + ctx_avail + syl_ids.size());
  prompt_ids.push_back(SYV10_BOS_ID);
  prompt_ids.push_back(SYV10_IME_CTX_ID);
  for (size_t i = 0; i < ctx_avail; ++i) prompt_ids.push_back(session->ctx_ids[ctx_start + i]);
  prompt_ids.push_back(use_jp ? SYV10_IME_JP_ID : SYV10_IME_PY_ID);
  prompt_ids.insert(prompt_ids.end(), syl_ids.begin(), syl_ids.end());
  prompt_ids.push_back(SYV10_IME_HZ_ID);

  // Parse allowed single-character token IDs per syllable.
  std::vector<std::vector<int32_t>> allowed_by_step(syllable_count);
  std::vector<std::pair<int32_t, float>> tmp_allow;
  for (size_t s = 0; s < syllable_count; ++s) {
    if (!parse_allowed_char_ids(tok, allowed_chars_utf8[s], nullptr, tmp_allow)) return 0;
    allowed_by_step[s].reserve(tmp_allow.size());
    for (const auto& kv : tmp_allow) allowed_by_step[s].push_back(kv.first);
  }

  // Exact-query hit cache (0 forward passes on repeated Rime candidate paging).
  if (session->tier3_cache_valid && session->tier3_last_beam == beam_width &&
      session->tier3_last_topk >= top_k && session->tier3_last_prompt_ids == prompt_ids &&
      session->tier3_last_allowed == allowed_by_step) {
    int n_ret = std::min<int>(top_k, static_cast<int>(session->tier3_last_hyps.size()));
    for (int i = 0; i < n_ret; ++i) out_hyps[i] = session->tier3_last_hyps[static_cast<size_t>(i)];
    return n_ret;
  }

  const uint32_t D = h.d_model;
  const uint32_t P = static_cast<uint32_t>(prompt_ids.size());
  const uint32_t max_nodes = P + static_cast<uint32_t>(syllable_count) * static_cast<uint32_t>(beam_width);

  auto& pool = session->tier3_pool;
  bool reallocated = (pool.cap < max_nodes || pool.k_pool.empty());
  if (reallocated) {
    pool.ensure_capacity(std::max<uint32_t>(max_nodes, syv10_session::kMaxTier3PoolNodes),
                         h.n_layers, session->base->kv_dim, D, session->base->use_boundary_conv1d);
    session->tier3_cached_prompt_ids.clear();
  }

  // 1. Incremental <bos><ime_ctx>ctx<ime_py|ime_jp>syl_1..syl_k KV-cache reuse:
  // Preserves already-computed K/V/Conv1d states in tier3_pool[0..lcp-1] and forwards only
  // newly appended syllables + <ime_hz>.
  uint32_t lcp = 0;
  if (session->tier3_cache_valid && !reallocated) {
    const size_t max_lcp = std::min(session->tier3_cached_prompt_ids.size(), prompt_ids.size() - 1);
    while (lcp < max_lcp && session->tier3_cached_prompt_ids[lcp] == prompt_ids[lcp]) {
      ++lcp;
    }
  }
  pool.nodes.resize(lcp);
  if (lcp < P) {
    std::vector<int32_t> new_slots;
    new_slots.reserve(P - lcp);
    for (uint32_t u = lcp; u < P; ++u) {
      syv10_session::CandTrieNode tn;
      tn.token_id = prompt_ids[u];
      tn.parent = (u == 0) ? -1 : static_cast<int32_t>(u - 1);
      tn.depth = u;
      tn.is_reset = is_boundary_reset_token(prompt_ids[u]) ? 1 : 0;
      if (u == 0) {
        tn.eng_prev[0] = 0;
        tn.eng_prev[1] = 0;
      } else {
        tn.eng_prev[0] = pool.nodes[u - 1].eng_prev[1];
        tn.eng_prev[1] = pool.nodes[u - 1].token_id;
      }
      pool.nodes.push_back(tn);
      new_slots.push_back(static_cast<int32_t>(u));
    }
    // Batched causal prefill of the phonetic prompt tail (chunks <=64)!
    constexpr uint32_t kPrefillChunk = 64;
    for (uint32_t off = 0; off < P - lcp; off += kPrefillChunk) {
      uint32_t chunk = std::min(kPrefillChunk, (P - lcp) - off);
      session->step_causal_batch_pool(pool, new_slots.data() + off, chunk, lcp + off, active_packs);
    }
  }

  // Record prompt prefix excluding trailing <ime_hz> as valid in tier3_pool[0..P-2].
  session->tier3_cached_prompt_ids.assign(prompt_ids.begin(), prompt_ids.end() - 1);
  session->tier3_cache_valid = true;

  struct BeamState {
    float score = 0.0f;
    int32_t node_id = -1;
    std::vector<int32_t> seq;
  };
  std::vector<BeamState> beams(1);
  beams[0].score = 0.0f;
  beams[0].node_id = static_cast<int32_t>(P - 1);

  struct CandExp {
    float score;
    int32_t parent_node;
    int32_t tid;
    size_t parent_beam;
  };
  std::vector<CandExp> exps;
  std::vector<float> step_logits;
  const float bias = h.lm_head_bias;

  // 2. Syllable-by-syllable constrained beam search (batched by beam_width).
  for (size_t s = 0; s < syllable_count; ++s) {
    const auto& allowed = allowed_by_step[s];
    step_logits.resize(allowed.size());
    exps.clear();

    for (size_t bi = 0; bi < beams.size(); ++bi) {
      const float* bh = pool.hidden_pool.data() + static_cast<size_t>(beams[bi].node_id) * D;
      float max_l = -1e30f;
#if SYV10_USE_DOTPROD
      if (session->base->embed_tokens.dtype == kDTypeQ8Row && cpu_has_dotprod()) {
        int8_t qh_stack[2048], ql_stack[2048];
        std::vector<int8_t> qh_heap, ql_heap;
        int8_t* qh = qh_stack;
        int8_t* ql = ql_stack;
        if (D > 2048) {
          qh_heap.resize(D);
          ql_heap.resize(D);
          qh = qh_heap.data();
          ql = ql_heap.data();
        }
        const float x_scale = quantize_vec_dual15(bh, D, qh, ql);
        const int8_t* w_base = session->base->embed_tokens.i8();
        const float* w_scales = session->base->embed_tokens.scales_f32();
        for (size_t mi = 0; mi < allowed.size(); ++mi) {
          const uint32_t r = static_cast<uint32_t>(allowed[mi]);
          float sc = dot_q8_row_dp15(w_base + static_cast<size_t>(r) * D, w_scales[r], qh, ql,
                                     x_scale, D) +
                     bias;
          step_logits[mi] = sc;
          if (sc > max_l) max_l = sc;
        }
      } else
#endif
      {
        for (size_t mi = 0; mi < allowed.size(); ++mi) {
          float sc =
              dot_matrix_row(session->base->embed_tokens, static_cast<uint32_t>(allowed[mi]), bh) +
              bias;
          step_logits[mi] = sc;
          if (sc > max_l) max_l = sc;
        }
      }
      float lse = log_sum_exp_vec(step_logits.data(), allowed.size(), max_l);

      std::vector<size_t> idxs(allowed.size());
      for (size_t mi = 0; mi < allowed.size(); ++mi) idxs[mi] = mi;
      size_t k_take = std::min<size_t>(static_cast<size_t>(beam_width), allowed.size());
      std::partial_sort(idxs.begin(), idxs.begin() + static_cast<ptrdiff_t>(k_take), idxs.end(),
                        [&](size_t a, size_t b) { return step_logits[a] > step_logits[b]; });
      for (size_t j = 0; j < k_take; ++j) {
        size_t mi = idxs[j];
        exps.push_back(
            {beams[bi].score + (step_logits[mi] - lse), beams[bi].node_id, allowed[mi], bi});
      }
    }

    std::sort(exps.begin(), exps.end(),
              [](const CandExp& a, const CandExp& b) { return a.score > b.score; });
    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), exps.size());

    if (s + 1 == syllable_count) {
      int written = 0;
      for (size_t i = 0; i < keep && written < top_k; ++i) {
        std::vector<int32_t> seq = beams[exps[i].parent_beam].seq;
        seq.push_back(exps[i].tid);
        std::string txt = tok.decode(seq.data(), seq.size(), true);
        if (txt.empty()) continue;
        bool dup = false;
        for (int j = 0; j < written; ++j) {
          if (txt == out_hyps[j].text) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        copy_utf8_trunc(out_hyps[written].text, sizeof(out_hyps[written].text), txt);
        out_hyps[written].score = exps[i].score;
        ++written;
      }
      session->tier3_last_prompt_ids = std::move(prompt_ids);
      session->tier3_last_allowed = std::move(allowed_by_step);
      session->tier3_last_beam = beam_width;
      session->tier3_last_topk = top_k;
      session->tier3_last_hyps.assign(out_hyps, out_hyps + written);
      return written;
    }

    const uint32_t depth = P + static_cast<uint32_t>(s);
    std::vector<int32_t> batch_slots;
    batch_slots.reserve(keep);
    std::vector<BeamState> next_beams(keep);
    for (size_t i = 0; i < keep; ++i) {
      int32_t par = exps[i].parent_node;
      int32_t nid = static_cast<int32_t>(pool.nodes.size());
      syv10_session::CandTrieNode tn;
      tn.token_id = exps[i].tid;
      tn.parent = par;
      tn.depth = depth;
      tn.is_reset = is_boundary_reset_token(exps[i].tid) ? 1 : 0;
      tn.eng_prev[0] = pool.nodes[static_cast<size_t>(par)].eng_prev[1];
      tn.eng_prev[1] = pool.nodes[static_cast<size_t>(par)].token_id;
      pool.nodes.push_back(tn);
      batch_slots.push_back(nid);

      next_beams[i].score = exps[i].score;
      next_beams[i].node_id = nid;
      next_beams[i].seq = beams[exps[i].parent_beam].seq;
      next_beams[i].seq.push_back(exps[i].tid);
    }
    session->step_pool_nodes(pool, batch_slots.data(), batch_slots.size(), depth, active_packs,
                             /*use_main_kv=*/false);
    beams = std::move(next_beams);
  }
  return 0;
}

SYV10_API int syv10_generate_from_pinyin(syv10_session_t* session, const char* const* syllables,
                                         const char* const* allowed_chars_utf8,
                                         size_t syllable_count, int beam_width, int top_k,
                                         syv10_hypothesis_t* out_hyps) {
  return syv10_generate_from_phonetic(session, /*is_jyutping=*/-1, syllables, allowed_chars_utf8,
                                      syllable_count, beam_width, top_k, out_hyps);
}

SYV10_API int syv10_score_token_profile(syv10_session_t* session, const char* candidate_utf8,
                                        float* out_char_scores, size_t max_chars) {
  if (!session || !candidate_utf8 || !out_char_scores || max_chars == 0) return -1;
  if (candidate_utf8[0] == '\0') return 0;
  if (session->kv_len == 0) {
    if (syv10_session_set_context(session, "", 0) < 0) return -1;
  }

  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return -1;

  const auto& h = session->base->hdr;
  const auto& tok = session->base->tokenizer;
  const uint32_t D = h.d_model;
  const uint32_t avail = (h.max_seq_len > session->kv_len) ? (h.max_seq_len - session->kv_len) : 0;
  if (avail == 0) return -1;

  // Tokenize identically to UnifiedTokenizer::encode while tracking token count per UTF-8 codepoint.
  std::vector<int32_t> tokens;
  std::vector<size_t> char_tok_counts;
  const std::string_view text(candidate_utf8);
  const size_t n = text.size();
  size_t i = 0;
  while (i < n && tokens.size() < avail) {
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (c < 0x80u) {
      size_t j = i;
      while (j < n && static_cast<unsigned char>(text[j]) < 0x80u) ++j;
      size_t pos = i;
      while (pos < j && tokens.size() < avail) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        size_t max_l = std::min(tok.max_ascii_len, j - pos);
        for (size_t l = max_l; l >= 1; --l) {
          auto it = tok.ascii_trie.find(text.substr(pos, l));
          if (it != tok.ascii_trie.end()) {
            matched_id = it->second;
            matched_len = l;
            break;
          }
        }
        if (matched_id >= 0) {
          tokens.push_back(matched_id);
          char_tok_counts.push_back(1);
          for (size_t k = 1; k < matched_len; ++k) char_tok_counts.push_back(0);
          pos += matched_len;
        } else {
          tokens.push_back(static_cast<int32_t>(kByteOffset + static_cast<unsigned char>(text[pos])));
          char_tok_counts.push_back(1);
          ++pos;
        }
      }
      i = j;
    } else {
      size_t clen = 1;
      if ((c & 0xE0u) == 0xC0u) clen = 2;
      else if ((c & 0xF0u) == 0xE0u) clen = 3;
      else if ((c & 0xF8u) == 0xF0u) clen = 4;
      if (i + clen > n) clen = 1;
      auto it = tok.unicode_char_to_id.find(text.substr(i, clen));
      if (it != tok.unicode_char_to_id.end()) {
        tokens.push_back(it->second);
        char_tok_counts.push_back(1);
      } else {
        size_t added = 0;
        for (size_t k = 0; k < clen && tokens.size() < avail; ++k) {
          tokens.push_back(
              static_cast<int32_t>(kByteOffset + static_cast<unsigned char>(text[i + k])));
          ++added;
        }
        char_tok_counts.push_back(added);
      }
      i += clen;
    }
  }
  if (tokens.empty()) return 0;

  // Reuse cand_pool directly (0 forward passes when candidate_utf8 was just scored!).
  session->cand_pool.ensure_capacity(syv10_session::kMaxCandCacheNodes, h.n_layers,
                                     session->base->kv_dim, D, session->base->use_boundary_conv1d);
  if (!session->cand_pool.valid) {
    session->cand_pool.nodes.clear();
    session->cand_pool.edge_to_node.clear();
    session->cand_pool.valid = true;
  }

  std::vector<int32_t> parents(tokens.size(), -1);
  auto ensure_nodes = [&](std::vector<std::pair<int32_t, uint32_t>>& newly_added) -> bool {
    newly_added.clear();
    const size_t orig_n = session->cand_pool.nodes.size();
    std::vector<uint64_t> added_keys;
    int32_t cur_parent = -1;
    for (size_t j = 0; j < tokens.size(); ++j) {
      parents[j] = cur_parent;
      if (j + 1 >= tokens.size()) break;
      uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                     static_cast<uint64_t>(static_cast<uint32_t>(tokens[j]));
      auto it = session->cand_pool.edge_to_node.find(key);
      if (it != session->cand_pool.edge_to_node.end()) {
        cur_parent = it->second;
      } else {
        if (session->cand_pool.nodes.size() >= session->cand_pool.cap) {
          session->cand_pool.nodes.resize(orig_n);
          for (uint64_t k : added_keys) session->cand_pool.edge_to_node.erase(k);
          return false;
        }
        int32_t nid = static_cast<int32_t>(session->cand_pool.nodes.size());
        syv10_session::CandTrieNode tn;
        tn.token_id = tokens[j];
        tn.parent = cur_parent;
        tn.depth = static_cast<uint32_t>(j);
        tn.is_reset = is_boundary_reset_token(tokens[j]) ? 1 : 0;
        if (cur_parent < 0) {
          tn.eng_prev[0] = session->engram_prev[0];
          tn.eng_prev[1] = session->engram_prev[1];
        } else {
          tn.eng_prev[0] = session->cand_pool.nodes[static_cast<size_t>(cur_parent)].eng_prev[1];
          tn.eng_prev[1] = session->cand_pool.nodes[static_cast<size_t>(cur_parent)].token_id;
        }
        session->cand_pool.nodes.push_back(tn);
        session->cand_pool.edge_to_node.emplace(key, nid);
        added_keys.push_back(key);
        newly_added.emplace_back(nid, static_cast<uint32_t>(j));
        cur_parent = nid;
      }
    }
    return true;
  };

  std::vector<std::pair<int32_t, uint32_t>> newly_added;
  if (!ensure_nodes(newly_added)) {
    session->cand_pool.nodes.clear();
    session->cand_pool.edge_to_node.clear();
    if (!ensure_nodes(newly_added)) return -1;
  }
  for (const auto& nd : newly_added) {
    int32_t slot = nd.first;
    session->step_pool_nodes(session->cand_pool, &slot, 1, nd.second, active_packs,
                             /*use_main_kv=*/true);
  }

  const float bias = h.lm_head_bias;
  size_t tok_cursor = 0;
  size_t out_n = std::min(char_tok_counts.size(), max_chars);
  for (size_t c = 0; c < out_n; ++c) {
    size_t cnt = char_tok_counts[c];
    float sum = 0.0f;
    for (size_t k = 0; k < cnt && tok_cursor < tokens.size(); ++k, ++tok_cursor) {
      int32_t par = parents[tok_cursor];
      const float* h_ptr =
          (par < 0) ? session->last_hidden.data()
                    : (session->cand_pool.hidden_pool.data() + static_cast<size_t>(par) * D);
      sum += dot_matrix_row(session->base->embed_tokens, static_cast<uint32_t>(tokens[tok_cursor]),
                            h_ptr) +
             bias;
    }
    out_char_scores[c] = sum;
  }
  return static_cast<int>(out_n);
}

SYV10_API int syv10_patch_span(syv10_session_t* session, const char* prefix_utf8,
                               const char* const* allowed_chars_utf8,
                               const float* const* allowed_penalties, size_t span_len,
                               const char* suffix_utf8, int beam_width, int top_k,
                               syv10_hypothesis_t* out_hyps) {
  if (!session || !allowed_chars_utf8 || !out_hyps) return 0;
  if (span_len == 0 || span_len > 6 || top_k <= 0) return 0;
  if (session->kv_len == 0) {
    if (syv10_session_set_context(session, "", 0) < 0) return 0;
  }

  std::vector<const PackWeights*> active_packs;
  session->collect_active_packs(active_packs);
  if (active_packs.empty()) return 0;

  const auto& h = session->base->hdr;
  const auto& tok = session->base->tokenizer;
  const uint32_t D = h.d_model;
  const float bias = h.lm_head_bias;
  constexpr uint32_t kCap = syv10_session::kMaxCandCacheNodes;

  beam_width = std::clamp(beam_width, 1, 8);
  top_k = std::clamp(top_k, 1, beam_width);

  const std::string prefix_str = prefix_utf8 ? std::string(prefix_utf8) : std::string();
  const std::string suffix_str = suffix_utf8 ? std::string(suffix_utf8) : std::string();
  std::vector<int32_t> prefix_ids =
      prefix_str.empty() ? std::vector<int32_t>{} : tok.encode(prefix_str, false, false);
  std::vector<int32_t> suffix_ids =
      suffix_str.empty() ? std::vector<int32_t>{} : tok.encode(suffix_str, false, false);

  const size_t total_seq = prefix_ids.size() + span_len + suffix_ids.size();
  if (session->kv_len + total_seq > h.max_seq_len) return 0;

  std::vector<std::vector<std::pair<int32_t, float>>> allowed_by_step(span_len);
  for (size_t s = 0; s < span_len; ++s) {
    const float* pens = allowed_penalties ? allowed_penalties[s] : nullptr;
    if (!parse_allowed_char_ids(tok, allowed_chars_utf8[s], pens, allowed_by_step[s])) return 0;
  }

  session->cand_pool.ensure_capacity(kCap, h.n_layers, session->base->kv_dim, D,
                                     session->base->use_boundary_conv1d);
  if (!session->cand_pool.valid) {
    session->cand_pool.nodes.clear();
    session->cand_pool.edge_to_node.clear();
    session->cand_pool.valid = true;
  }
  const size_t worst_needed =
      prefix_ids.size() + static_cast<size_t>(beam_width) * (span_len + suffix_ids.size()) + 4;
  if (worst_needed >= kCap) return 0;
  if (session->cand_pool.nodes.size() + worst_needed >= kCap) {
    session->cand_pool.nodes.clear();
    session->cand_pool.edge_to_node.clear();
  }

  auto get_or_insert = [&](int32_t parent_id, int32_t tid, uint32_t depth,
                           std::vector<int32_t>& newly_added) -> int32_t {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(parent_id + 1)) << 32) |
                   static_cast<uint64_t>(static_cast<uint32_t>(tid));
    auto it = session->cand_pool.edge_to_node.find(key);
    if (it != session->cand_pool.edge_to_node.end()) return it->second;
    int32_t nid = static_cast<int32_t>(session->cand_pool.nodes.size());
    syv10_session::CandTrieNode tn;
    tn.token_id = tid;
    tn.parent = parent_id;
    tn.depth = depth;
    tn.is_reset = is_boundary_reset_token(tid) ? 1 : 0;
    if (parent_id < 0) {
      tn.eng_prev[0] = session->engram_prev[0];
      tn.eng_prev[1] = session->engram_prev[1];
    } else {
      tn.eng_prev[0] = session->cand_pool.nodes[static_cast<size_t>(parent_id)].eng_prev[1];
      tn.eng_prev[1] = session->cand_pool.nodes[static_cast<size_t>(parent_id)].token_id;
    }
    session->cand_pool.nodes.push_back(tn);
    session->cand_pool.edge_to_node.emplace(key, nid);
    newly_added.push_back(nid);
    return nid;
  };

  // 1. Anchor onto prefix in cand_pool (0 forward passes on cache hit from Tier-1!)
  int32_t prefix_node_id = -1;
  std::vector<int32_t> prefix_parents(prefix_ids.size(), -1);
  for (size_t j = 0; j < prefix_ids.size(); ++j) {
    prefix_parents[j] = prefix_node_id;
    std::vector<int32_t> added;
    prefix_node_id = get_or_insert(prefix_node_id, prefix_ids[j], static_cast<uint32_t>(j), added);
    if (!added.empty()) {
      session->step_pool_nodes(session->cand_pool, added.data(), added.size(),
                               static_cast<uint32_t>(j), active_packs, /*use_main_kv=*/true);
    }
  }
  float prefix_score = 0.0f;
  for (size_t j = 0; j < prefix_ids.size(); ++j) {
    const float* h_ptr =
        (prefix_parents[j] < 0)
            ? session->last_hidden.data()
            : (session->cand_pool.hidden_pool.data() + static_cast<size_t>(prefix_parents[j]) * D);
    prefix_score += dot_matrix_row(session->base->embed_tokens,
                                   static_cast<uint32_t>(prefix_ids[j]), h_ptr) +
                    bias;
  }

  // 2. Narrow constrained beam search over ONLY `span_len` positions (batched in cand_pool!).
  struct PatchBeam {
    float score = 0.0f;
    int32_t node_id = -1;
    std::vector<int32_t> seq;
  };
  std::vector<PatchBeam> beams(1);
  beams[0].score = prefix_score;
  beams[0].node_id = prefix_node_id;

  struct CandExp {
    float score;
    int32_t parent_node;
    int32_t tid;
    size_t parent_beam;
  };
  std::vector<CandExp> exps;
  std::vector<float> step_scores;

  for (size_t s = 0; s < span_len; ++s) {
    const auto& allowed = allowed_by_step[s];
    step_scores.resize(allowed.size());
    exps.clear();
    for (size_t bi = 0; bi < beams.size(); ++bi) {
      const float* bh =
          (beams[bi].node_id < 0)
              ? session->last_hidden.data()
              : (session->cand_pool.hidden_pool.data() + static_cast<size_t>(beams[bi].node_id) * D);
#if SYV10_USE_DOTPROD
      if (session->base->embed_tokens.dtype == kDTypeQ8Row && cpu_has_dotprod()) {
        int8_t qh_stack[2048], ql_stack[2048];
        std::vector<int8_t> qh_heap, ql_heap;
        int8_t* qh = qh_stack;
        int8_t* ql = ql_stack;
        if (D > 2048) {
          qh_heap.resize(D);
          ql_heap.resize(D);
          qh = qh_heap.data();
          ql = ql_heap.data();
        }
        const float x_scale = quantize_vec_dual15(bh, D, qh, ql);
        const int8_t* w_base = session->base->embed_tokens.i8();
        const float* w_scales = session->base->embed_tokens.scales_f32();
        for (size_t mi = 0; mi < allowed.size(); ++mi) {
          const uint32_t r = static_cast<uint32_t>(allowed[mi].first);
          step_scores[mi] = dot_q8_row_dp15(w_base + static_cast<size_t>(r) * D, w_scales[r], qh,
                                            ql, x_scale, D) +
                            bias + allowed[mi].second;
        }
      } else
#endif
      {
        for (size_t mi = 0; mi < allowed.size(); ++mi) {
          step_scores[mi] =
              dot_matrix_row(session->base->embed_tokens, static_cast<uint32_t>(allowed[mi].first),
                             bh) +
              bias + allowed[mi].second;
        }
      }
      std::vector<size_t> idxs(allowed.size());
      for (size_t mi = 0; mi < allowed.size(); ++mi) idxs[mi] = mi;
      size_t k_take = std::min<size_t>(static_cast<size_t>(beam_width), allowed.size());
      std::partial_sort(idxs.begin(), idxs.begin() + static_cast<ptrdiff_t>(k_take), idxs.end(),
                        [&](size_t a, size_t b) { return step_scores[a] > step_scores[b]; });
      for (size_t j = 0; j < k_take; ++j) {
        size_t mi = idxs[j];
        exps.push_back(
            {beams[bi].score + step_scores[mi], beams[bi].node_id, allowed[mi].first, bi});
      }
    }
    std::sort(exps.begin(), exps.end(),
              [](const CandExp& a, const CandExp& b) { return a.score > b.score; });
    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), exps.size());

    const bool need_hidden_after = (s + 1 < span_len) || !suffix_ids.empty();
    const uint32_t depth = static_cast<uint32_t>(prefix_ids.size() + s);
    std::vector<int32_t> newly_added;
    std::vector<PatchBeam> next_beams(keep);
    for (size_t i = 0; i < keep; ++i) {
      next_beams[i].score = exps[i].score;
      next_beams[i].seq = beams[exps[i].parent_beam].seq;
      next_beams[i].seq.push_back(exps[i].tid);
      if (need_hidden_after) {
        next_beams[i].node_id = get_or_insert(exps[i].parent_node, exps[i].tid, depth, newly_added);
      }
    }
    if (need_hidden_after && !newly_added.empty()) {
      session->step_pool_nodes(session->cand_pool, newly_added.data(), newly_added.size(), depth,
                               active_packs, /*use_main_kv=*/true);
    }
    beams = std::move(next_beams);
  }

  // 3. Evaluate right-context `suffix_ids` across all surviving beams via level-batched Trie-GEMM.
  if (!suffix_ids.empty()) {
    std::vector<int32_t> cur_nodes(beams.size());
    for (size_t bi = 0; bi < beams.size(); ++bi) cur_nodes[bi] = beams[bi].node_id;
    for (size_t j = 0; j < suffix_ids.size(); ++j) {
      const uint32_t depth = static_cast<uint32_t>(prefix_ids.size() + span_len + j);
      for (size_t bi = 0; bi < beams.size(); ++bi) {
        int32_t par = cur_nodes[bi];
        const float* h_ptr =
            (par < 0) ? session->last_hidden.data()
                      : (session->cand_pool.hidden_pool.data() + static_cast<size_t>(par) * D);
        beams[bi].score += dot_matrix_row(session->base->embed_tokens,
                                          static_cast<uint32_t>(suffix_ids[j]), h_ptr) +
                           bias;
      }
      if (j + 1 < suffix_ids.size()) {
        std::vector<int32_t> newly_added;
        for (size_t bi = 0; bi < beams.size(); ++bi) {
          cur_nodes[bi] = get_or_insert(cur_nodes[bi], suffix_ids[j], depth, newly_added);
        }
        if (!newly_added.empty()) {
          session->step_pool_nodes(session->cand_pool, newly_added.data(), newly_added.size(),
                                   depth, active_packs, /*use_main_kv=*/true);
        }
      }
    }
    std::sort(beams.begin(), beams.end(),
              [](const PatchBeam& a, const PatchBeam& b) { return a.score > b.score; });
  }

  // 4. Emit top_k full-sentence hypotheses (UTF-8 boundary-safe truncation).
  int written = 0;
  std::vector<std::string> emitted;
  for (size_t i = 0; i < beams.size() && written < top_k; ++i) {
    std::string full =
        prefix_str + tok.decode(beams[i].seq.data(), beams[i].seq.size(), true) + suffix_str;
    if (full.empty() || std::find(emitted.begin(), emitted.end(), full) != emitted.end()) continue;
    emitted.push_back(full);
    copy_utf8_trunc(out_hyps[written].text, sizeof(out_hyps[written].text), full);
    out_hyps[written].score = beams[i].score;
    ++written;
  }
  return written;
}

SYV10_API syv10_status_t syv10_asr_project_taps(syv10_session_t* session,
                                                const float* const* tap_features,
                                                size_t num_tap_layers, size_t num_frames,
                                                float* out_audio_embeds,
                                                float* out_ctc_logits_25hz) {
  if (!session || !session->asr) return SYV10_ERR_NOT_LOADED;
  const syv10_asr_t* asr = session->asr;
  const auto& ah = asr->hdr;
  if (!tap_features || !out_audio_embeds || num_frames == 0 ||
      num_tap_layers != ah.num_tap_layers) {
    return SYV10_ERR_INVALID_ARG;
  }
  for (size_t i = 0; i < num_tap_layers; ++i) {
    if (!tap_features[i]) return SYV10_ERR_INVALID_ARG;
  }

  const uint32_t Da = ah.audio_encoder_dim;
  const uint32_t D = ah.d_model;
  const uint32_t E = ah.audio_projector_experts;
  const uint32_t Pff = ah.audio_projector_ffn_dim;
  const uint32_t V = session->base->hdr.vocab_size;

  // Softmax over fusion_logits
  std::vector<float> fw(num_tap_layers);
  float max_fl = asr->fusion_logits[0];
  for (size_t i = 1; i < num_tap_layers; ++i) max_fl = std::max(max_fl, asr->fusion_logits[i]);
  float sum_fl = 0.0f;
  for (size_t i = 0; i < num_tap_layers; ++i) {
    fw[i] = std::exp(asr->fusion_logits[i] - max_fl);
    sum_fl += fw[i];
  }
  for (size_t i = 0; i < num_tap_layers; ++i) fw[i] /= sum_fl;

  std::vector<float> norm_tap(Da);
  std::vector<float> fused(Da);
  std::vector<float> exp_gate(Pff);
  std::vector<float> exp_up(Pff);
  std::vector<float> proj(D);
  std::vector<float> r_probs(E);
  std::vector<float> neck(D);
  std::vector<float> phase(2 * D);
  std::vector<float> up_frame(D);

  for (size_t t = 0; t < num_frames; ++t) {
    // 1. Streaming in-place normalized weighted sum across encoder tap layers
    std::memset(fused.data(), 0, sizeof(float) * Da);
    for (size_t i = 0; i < num_tap_layers; ++i) {
      rms_norm(tap_features[i] + t * static_cast<size_t>(Da), asr->tap_norms[i], Da,
               ah.rms_norm_eps, norm_tap.data());
      const float w = fw[i];
      for (uint32_t d = 0; d < Da; ++d) fused[d] += w * norm_tap[d];
    }
    rms_norm(fused.data(), asr->fusion_norm, Da, ah.rms_norm_eps, fused.data());

    // 2. FP32 router + MoE SwiGLU Projector
    float max_rl = -1e30f;
    for (uint32_t e = 0; e < E; ++e) {
      float rl = dot_fp32(fused.data(), asr->proj_router + static_cast<size_t>(e) * Da, Da);
      r_probs[e] = rl;
      if (rl > max_rl) max_rl = rl;
    }
    float sum_rp = 0.0f;
    for (uint32_t e = 0; e < E; ++e) {
      r_probs[e] = std::exp(r_probs[e] - max_rl);
      sum_rp += r_probs[e];
    }
    for (uint32_t e = 0; e < E; ++e) r_probs[e] /= sum_rp;

    std::memset(proj.data(), 0, sizeof(float) * D);
    for (uint32_t e = 0; e < E; ++e) {
      const auto& ex = asr->experts[e];
      for (uint32_t r = 0; r < Pff; ++r) {
        float g = dot_matrix_row(ex.w_gate, r, fused.data());
        float u = dot_matrix_row(ex.w_up, r, fused.data());
        exp_gate[r] = silu_f(g) * u;
      }
      const float rp = r_probs[e];
      for (uint32_t r = 0; r < D; ++r) {
        proj[r] += rp * dot_matrix_row(ex.w_down, r, exp_gate.data());
      }
    }
    float* emb_dst = out_audio_embeds + t * static_cast<size_t>(D);
    rms_norm(proj.data(), asr->out_norm, D, ah.rms_norm_eps, emb_dst);

    // 3. Optional 25 Hz 2x asymmetric sub-pixel Aux-CTC (tied embed_tokens, NO lm_head_bias)
    if (out_ctc_logits_25hz) {
      for (uint32_t r = 0; r < D; ++r) {
        neck[r] = silu_f(dot_matrix_row(asr->ctc_neck, r, emb_dst));
      }
      for (uint32_t r = 0; r < 2 * D; ++r) {
        phase[r] = dot_matrix_row(asr->ctc_phase_proj, r, neck.data());
      }
      for (uint32_t ph = 0; ph < 2; ++ph) {
        for (uint32_t d = 0; d < D; ++d) up_frame[d] = neck[d] + phase[ph * D + d];
        rms_norm(up_frame.data(), asr->ctc_norm, D, ah.rms_norm_eps, up_frame.data());
        float* ctc_dst = out_ctc_logits_25hz + (2 * t + ph) * static_cast<size_t>(V);
        session->compute_full_logits(up_frame.data(), ctc_dst, false);
        if (asr->has_asr_ctrl_embeds) {
          const float* blank_row = asr->asr_ctrl_embeds + static_cast<size_t>(SYV10_CTC_BLANK_ID - 4) * D;
          float b_dot = 0.0f;
          for (uint32_t d = 0; d < D; ++d) b_dot += up_frame[d] * blank_row[d];
          ctc_dst[SYV10_CTC_BLANK_ID] = b_dot + asr->ctc_blank_bias;
        }
      }
    }
  }
  return SYV10_OK;
}

SYV10_API int syv10_asr_decode_greedy(syv10_session_t* session, const float* audio_embeds,
                                      size_t num_frames, const char* context_hotwords_utf8,
                                      size_t context_len, int32_t lang_token_id,
                                      int32_t mode_token_id, size_t max_new_tokens,
                                      int32_t* out_token_ids) {
  if (!session || !audio_embeds || num_frames == 0 || (!out_token_ids && max_new_tokens > 0)) {
    return SYV10_ERR_INVALID_ARG;
  }
  session->reset_state();
  session->asr_mode = true;
  struct AsrModeGuard {
    syv10_session_t* s;
    ~AsrModeGuard() { s->asr_mode = false; }
  } asr_guard{session};

  // Build ASR prompt prefix: <bos> <lang> <mode> [<ctx_start> ctx <ctx_end>] <audio_start>
  std::vector<int32_t> prefix;
  prefix.push_back(SYV10_BOS_ID);
  prefix.push_back(lang_token_id >= 0 ? lang_token_id : SYV10_LANG_AUTO_ID);
  prefix.push_back(mode_token_id >= 0 ? mode_token_id : SYV10_VERBATIM_ID);
  if (context_hotwords_utf8 && context_len > 0) {
    prefix.push_back(SYV10_CTX_START_ID);
    auto ctx_ids = session->base->tokenizer.encode(
        std::string_view(context_hotwords_utf8, context_len), false, false);
    prefix.insert(prefix.end(), ctx_ids.begin(), ctx_ids.end());
    prefix.push_back(SYV10_CTX_END_ID);
  }
  prefix.push_back(SYV10_AUDIO_START_ID);

  syv10_status_t st = syv10_forward_tokens(session, prefix.data(), prefix.size(), nullptr, 0);
  if (st != SYV10_OK) return st;

  // Feed audio frames with audio_frame_mask = 1 (routes exclusively to speech_ffn)
  std::vector<int32_t> audio_etids(num_frames, 0);
  std::vector<uint8_t> audio_reset(num_frames, 0);
  std::vector<uint8_t> audio_mask(num_frames, 1);
  st = syv10_forward_embeds(session, audio_embeds, audio_etids.data(), audio_reset.data(),
                            audio_mask.data(), num_frames, nullptr, 0);
  if (st != SYV10_OK) return st;

  // Feed <audio_end> (triggers boundary conv1d reset so audio never bleeds into decoded text)
  const uint32_t V = session->base->hdr.vocab_size;
  std::vector<float> logits(V);
  int32_t audio_end = SYV10_AUDIO_END_ID;
  st = syv10_forward_tokens(session, &audio_end, 1, logits.data(), 0);
  if (st != SYV10_OK) return st;

  size_t emitted = 0;
  for (size_t step = 0; step < max_new_tokens; ++step) {
    int32_t best_id = SYV10_EOS_ID;
    float best_val = logits[SYV10_EOS_ID];
    for (uint32_t v = kByteOffset; v < kPhoneticStart; ++v) {
      if (logits[v] > best_val) {
        best_val = logits[v];
        best_id = static_cast<int32_t>(v);
      }
    }
    if (best_id == SYV10_EOS_ID) break;
    out_token_ids[emitted++] = best_id;
    if (step + 1 < max_new_tokens) {
      st = syv10_forward_tokens(session, &best_id, 1, logits.data(), 0);
      if (st != SYV10_OK) return st;
    }
  }
  return static_cast<int>(emitted);
}

}  // extern "C"
