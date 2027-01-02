#pragma once

#include "speech_routing.h"
#include "quantized.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace songyan::mobile {
using songyan::QMatrix;
using songyan::QuantScratch;
constexpr uint32_t HD = 64;

// The keyboard stays alive after dictation. Return large audio and beam buffers
// to the OS immediately instead of leaving them in the keyboard's malloc arena.
#ifndef _WIN32
template<class T>
struct WorkspaceAllocator {
  using value_type = T;
  WorkspaceAllocator() = default;
  template<class U> WorkspaceAllocator(const WorkspaceAllocator<U>&) noexcept {}
  T* allocate(size_t n) {
    if (n > SIZE_MAX/sizeof(T)) throw std::bad_alloc();
    const size_t bytes = n*sizeof(T);
    if (bytes < 65536) return std::allocator<T>{}.allocate(n);
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return static_cast<T*>(p);
  }
  void deallocate(T* p, size_t n) noexcept {
    if (n*sizeof(T) < 65536) std::allocator<T>{}.deallocate(p, n);
    else munmap(p, n*sizeof(T));
  }
  bool operator==(const WorkspaceAllocator&) const noexcept = default;
};
using Floats = std::vector<float, WorkspaceAllocator<float>>;
#else
using Floats = std::vector<float>;
#endif

template<uint32_t Dim, class Group = songyan::Q8G32<Dim>>
struct PackedKV {
  // Every entry is filled before its first read. Leave unvisited pages clean.
  PackedKV() noexcept {}
  Group key, value;
};
template<uint32_t Dim, class Group = songyan::Q8G32<Dim>>
#ifdef _WIN32
using KVPages = std::vector<PackedKV<Dim, Group>>;
#else
using KVPages = std::vector<PackedKV<Dim, Group>, WorkspaceAllocator<PackedKV<Dim, Group>>>;
#endif
static_assert(sizeof(PackedKV<128>) == 2*(128+4*sizeof(uint16_t)));
static_assert(sizeof(PackedKV<HD>) == 2*(HD+2*sizeof(uint16_t)));

// Keep one quantization group in registers across all frames. A value
// still receives its scale before the multiply-add in the original order.
template<uint32_t Dim, class Entry>
inline void sum_cached_values(Entry entry, uint32_t length, const float* scores, float* dst) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  using Group = std::remove_cvref_t<decltype(entry(0).value)>;
  for (uint32_t g = 0; g < Dim/32; ++g) {
    float sum[32]{};
    for (uint32_t i = 0; i < length; ++i) {
      const auto& value = entry(i).value;
      __fp16 scale;
      std::memcpy(&scale, &value.scale[g], sizeof(scale));
      const float w = scores[i] * float(scale);
      if constexpr (std::is_same_v<Group, songyan::SpeechQ4G32>) {
        const auto* bytes = value.q + 16*g;
        for (uint32_t j = 0; j < 16; ++j) sum[j] += ((bytes[j]&15)-8)*w;
        for (uint32_t j = 0; j < 16; ++j) sum[j+16] += ((bytes[j]>>4)-8)*w;
      } else {
        for (uint32_t j = 0; j < 32; ++j) sum[j] += value.q[g*32+j]*w;
      }
    }
    std::copy_n(sum,32,dst+32*g);
  }
#else
  std::fill_n(dst,Dim,0.f);
  for (uint32_t i = 0; i < length; ++i) entry(i).value.accumulate(dst,scores[i]);
#endif
}

struct Header {
  char magic[4];
  uint32_t version, vocab, d, layers, heads, kv_heads, shared, expert, routed, top_k, limit;
  float eps, theta, bias;
  uint32_t step;
  uint64_t bytes;
  uint8_t pair[16];
  uint32_t bits, enc_layers, enc_dim, stride, taps[4];
  uint32_t response, language_layers;
  bool aligned() const noexcept { return version == 2; }
  uint32_t head_dim() const noexcept { return aligned() ? 128 : HD; }
};
static_assert(sizeof(Header) == 128);

struct Mapped {
  const uint8_t* data = nullptr;
  size_t size = 0;
  Mapped() = default;
  Mapped(const Mapped&) = delete;
  Mapped& operator=(const Mapped&) = delete;
  ~Mapped() {
    if (!data) return;
#ifdef _WIN32
    UnmapViewOfFile(data);
#else
    munmap(const_cast<uint8_t*>(data), size);
#endif
  }
  int open_file(const char* path) {
#ifdef _WIN32
    HANDLE file = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (file == INVALID_HANDLE_VALUE) return SYM_IO;
    LARGE_INTEGER n;
    bool ok = GetFileSizeEx(file, &n) && n.QuadPart >= 128 && n.QuadPart <= (1LL << 30);
    HANDLE map = ok ? CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    CloseHandle(file);
    if (!ok) return SYM_FORMAT;
    if (!map) return SYM_IO;
    size = static_cast<size_t>(n.QuadPart);
    data = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    CloseHandle(map);
    if (!data) return SYM_IO;
#else
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return SYM_IO;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 128 || st.st_size > (1LL << 30)) {
      close(fd);
      return SYM_FORMAT;
    }
    size = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return SYM_IO;
    data = static_cast<const uint8_t*>(mapped);
#endif
    return SYM_OK;
  }
};

struct Reader {
  const Mapped& file;
  uint32_t bits;
  size_t offset = 128;
  bool ok = true;
  const uint8_t* projection_bits = nullptr;
  template <class T> const T* take(size_t n) {
    if (!ok || offset > file.size || n > (file.size - offset) / sizeof(T)) {
      ok = false;
      return nullptr;
    }
    auto* data = reinterpret_cast<const T*>(file.data + offset);
    offset += (n * sizeof(T) + 63) & ~size_t(63);
    return data;
  }
  // A zero width in a dictation file selects one byte per block projection.
  // The front end, tied vocabulary and output adapters always use their fixed layout.
  bool read_projection_bits(size_t count) {
    if (bits != 0) return bits == 4 || bits == 8;
    projection_bits = take<uint8_t>(count);
    if (!ok) return false;
    for (size_t i = 0; i < count; ++i)
      if (projection_bits[i] != 4 && projection_bits[i] != 8) return false;
    return true;
  }
  QMatrix matrix(uint32_t rows, uint32_t cols, bool int8 = false) {
    QMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.is_int4 = !int8 && (projection_bits ? *projection_bits++ : bits) == 4;
    auto n = static_cast<size_t>(rows) * cols;
    m.data = take<uint8_t>(m.is_int4 ? n / 2 : n);
    if (m.is_int4) m.scales_f16 = take<uint16_t>(n / 32);
    else m.scales = take<float>(rows);
    return m;
  }
};

inline float dot(const float* x, const float* y, uint32_t n) {
#if defined(__ARM_NEON)
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
  uint32_t j = 0;
  for (; j + 8 <= n; j += 8) {
#if defined(__aarch64__)
    s0 = vfmaq_f32(s0, vld1q_f32(x + j), vld1q_f32(y + j));
    s1 = vfmaq_f32(s1, vld1q_f32(x + j + 4), vld1q_f32(y + j + 4));
#else
    s0 = vmlaq_f32(s0, vld1q_f32(x + j), vld1q_f32(y + j));
    s1 = vmlaq_f32(s1, vld1q_f32(x + j + 4), vld1q_f32(y + j + 4));
#endif
  }
  for (; j + 4 <= n; j += 4) {
#if defined(__aarch64__)
    s0 = vfmaq_f32(s0, vld1q_f32(x + j), vld1q_f32(y + j));
#else
    s0 = vmlaq_f32(s0, vld1q_f32(x + j), vld1q_f32(y + j));
#endif
  }
  s0 = vaddq_f32(s0, s1);
#if defined(__aarch64__)
  float sum = vaddvq_f32(s0);
#else
  float32x2_t p = vadd_f32(vget_low_f32(s0), vget_high_f32(s0));
  p = vpadd_f32(p, p);
  float sum = vget_lane_f32(p, 0);
#endif
  for (; j < n; ++j) sum += x[j] * y[j];
  return sum;
#elif defined(__AVX2__)
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  uint32_t j = 0;
  for (; j + 16 <= n; j += 16) {
#if defined(__FMA__) || defined(_MSC_VER)
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8), s1);
#else
    s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
    s1 = _mm256_add_ps(s1, _mm256_mul_ps(_mm256_loadu_ps(x + j + 8), _mm256_loadu_ps(y + j + 8)));
#endif
  }
  for (; j + 8 <= n; j += 8) {
#if defined(__FMA__) || defined(_MSC_VER)
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j), s0);
#else
    s0 = _mm256_add_ps(s0, _mm256_mul_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(y + j)));
#endif
  }
  s0 = _mm256_add_ps(s0, s1);
  __m128 lo = _mm256_castps256_ps128(s0);
  __m128 hi = _mm256_extractf128_ps(s0, 1);
  __m128 sum4 = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(sum4);
  __m128 sum2 = _mm_add_ps(sum4, shuf);
  shuf = _mm_movehl_ps(shuf, sum2);
  float sum = _mm_cvtss_f32(_mm_add_ss(sum2, shuf));
  for (; j < n; ++j) sum += x[j] * y[j];
  return sum;
#else
  float sum = 0;
  for (uint32_t j = 0; j < n; ++j) sum += x[j] * y[j];
  return sum;
#endif
}
inline uint32_t quiet_cut(const float* pcm, uint32_t center, uint32_t radius) {
  constexpr uint32_t hop = 160;
  uint32_t cut = center;
  float best = INFINITY;
  for (uint32_t t = center-radius; t <= center+radius; t += hop) {
    const float* segment = pcm+t-4*hop;
    const float power = dot(segment, segment, 8*hop);
    if (power < best) {
      cut = t;
      best = power;
    }
  }
  return cut;
}

// Keep both sides long enough to decode. Choose a quiet interval using only PCM.
inline uint32_t speech_window(const float* pcm, uint32_t samples, uint32_t seconds = 35) {
  if (samples <= seconds*16000) return samples;
  const uint32_t radius = std::min(2u, seconds/4)*16000;
  const uint32_t span = std::min(30u*16000, seconds*16000-radius);
  const uint32_t groups = 1+(samples-1)/span;
  return quiet_cut(pcm,samples/groups,radius);
}

inline void norm(const float* x, const float* w, float* out, uint32_t n, float eps) {
  const float inv = 1.f / std::sqrt(dot(x, x, n) / n + eps);
  for (uint32_t j = 0; j < n; ++j) out[j] = x[j] * inv * w[j];
}
inline void softmax(float* x, uint32_t n) {
  const float maxv = *std::max_element(x, x + n);
  float sum = 0.f;
  for (uint32_t j = 0; j < n; ++j) sum += (x[j] = std::exp(x[j] - maxv));
  for (uint32_t j = 0; j < n; ++j) x[j] /= sum;
}
inline void swiglu(float* a, const float* b, uint32_t n) {
  for (uint32_t j = 0; j < n; ++j) a[j] = (a[j] / (1.f + std::exp(-a[j]))) * b[j];
}
inline void add(float* dst, const float* x, float scale, uint32_t n) {
#if defined(__ARM_NEON)
  const float32x4_t vs = vdupq_n_f32(scale);
  uint32_t j = 0;
  for (; j + 8 <= n; j += 8) {
#if defined(__aarch64__)
    vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(x + j), vs));
    vst1q_f32(dst + j + 4, vfmaq_f32(vld1q_f32(dst + j + 4), vld1q_f32(x + j + 4), vs));
#else
    vst1q_f32(dst + j, vmlaq_f32(vld1q_f32(dst + j), vld1q_f32(x + j), vs));
    vst1q_f32(dst + j + 4, vmlaq_f32(vld1q_f32(dst + j + 4), vld1q_f32(x + j + 4), vs));
#endif
  }
  for (; j + 4 <= n; j += 4) {
#if defined(__aarch64__)
    vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vld1q_f32(x + j), vs));
#else
    vst1q_f32(dst + j, vmlaq_f32(vld1q_f32(dst + j), vld1q_f32(x + j), vs));
#endif
  }
  for (; j < n; ++j) dst[j] += scale * x[j];
#elif defined(__AVX2__)
  const __m256 vs = _mm256_set1_ps(scale);
  uint32_t j = 0;
  for (; j + 16 <= n; j += 16) {
#if defined(__FMA__) || defined(_MSC_VER)
    _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(_mm256_loadu_ps(x + j), vs, _mm256_loadu_ps(dst + j)));
    _mm256_storeu_ps(dst + j + 8, _mm256_fmadd_ps(_mm256_loadu_ps(x + j + 8), vs, _mm256_loadu_ps(dst + j + 8)));
#else
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_mul_ps(_mm256_loadu_ps(x + j), vs)));
    _mm256_storeu_ps(dst + j + 8, _mm256_add_ps(_mm256_loadu_ps(dst + j + 8), _mm256_mul_ps(_mm256_loadu_ps(x + j + 8), vs)));
#endif
  }
  for (; j + 8 <= n; j += 8) {
#if defined(__FMA__) || defined(_MSC_VER)
    _mm256_storeu_ps(dst + j, _mm256_fmadd_ps(_mm256_loadu_ps(x + j), vs, _mm256_loadu_ps(dst + j)));
#else
    _mm256_storeu_ps(dst + j, _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_mul_ps(_mm256_loadu_ps(x + j), vs)));
#endif
  }
  for (; j < n; ++j) dst[j] += scale * x[j];
#else
  for (uint32_t j = 0; j < n; ++j) dst[j] += scale * x[j];
#endif
}

using SpeechViews = std::array<std::span<const float>, 4>;
using SpeechReader = std::function<SpeechViews(const float*, uint32_t)>;

struct SpeechResult {
  std::string text;
  std::vector<uint32_t> ids;

  bool empty() const { return ids.empty() && text.empty(); }
  void join(const SpeechResult& part) {
    if (!part.ids.empty()) {
      if (!ids.empty()) ids.push_back(32 + ' ');
      ids.insert(ids.end(), part.ids.begin(), part.ids.end());
    } else {
      if (!text.empty()) text += ' ';
      text += part.text;
    }
  }
};

void acoustic_attention(const float* queries, const float* kv, float* context, float* probs,
                        uint32_t n, uint32_t count);
void aed_convolve(const float* src, uint32_t time, uint32_t width, uint32_t channels,
                  const float* kernel, const float* bias, float* dst);
uint32_t aed_frontend_features(const float* pcm, uint32_t samples, const float* mean,
                               const float* isigma, const float* filters, const float* first,
                               const float* first_bias, const float* second,
                               const float* second_bias, float* conv);

struct FrameDecoder;
struct Acoustic {
  virtual FrameDecoder* frame_decoder() noexcept { return nullptr; }
  virtual ~Acoustic() = default;
  virtual std::unique_ptr<dictation::Prefix> prefix() { return {}; }
  virtual int prepare(const float* pcm, uint32_t samples, SpeechInterrupt interrupt = {}) = 0;
  virtual void clear() = 0;
  virtual void cross(uint32_t layer, float* x) = 0;
  virtual const float* projected(uint32_t& count) const noexcept = 0;
};
#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
int open_ctc(const Header& keyboard, const char* path, std::unique_ptr<Acoustic>& out);
#endif
int open_acoustic(const Header& keyboard, const char* path, std::unique_ptr<Acoustic>& out);

}  // namespace songyan::mobile
