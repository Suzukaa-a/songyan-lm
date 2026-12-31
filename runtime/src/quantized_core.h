#pragma once

#include "quantized.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__aarch64__) && defined(__APPLE__)
#if !defined(__ARM_FEATURE_DOTPROD)
#define SYLM_RUNTIME_DOTPROD 1
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
#define SYLM_RUNTIME_I8MM 1
#endif
#elif defined(__aarch64__) && defined(__linux__)
#if !defined(__ARM_FEATURE_DOTPROD)
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#define SYLM_RUNTIME_DOTPROD 1
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#define SYLM_RUNTIME_I8MM 1
#endif
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
#if defined(SYLM_RUNTIME_I8MM)
#define SYLM_I8MM_ATTR __attribute__((target("i8mm")))
#else
#define SYLM_I8MM_ATTR
#endif
#endif

namespace songyan::quant {

// The speech encoder and decoder both reduce 5120-wide feed-forward states.
// Size group scales with the same bound as the unpacked weights.
inline constexpr uint32_t kMaxBatchedCols = 5120;
inline constexpr uint64_t kParallelQ4Work = 1200000ULL;

inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  __fp16 f;
  std::memcpy(&f, &h, sizeof(f));
  return static_cast<float>(f);
#else
  uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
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

inline float read_scale(const QMatrix& mat, size_t i) {
  if (!mat.scales_f16) return mat.scales[i];
  uint16_t bits = mat.scales_f16[i];
  if (mat.has_scale_delta) bits = uint16_t(bits + mat.scale_delta[i]);
  return fp16_to_fp32(bits);
}

inline uint16_t fp32_to_fp16(float x) {
#if defined(__aarch64__) || defined(_M_ARM64)
  __fp16 f = static_cast<__fp16>(x);
  uint16_t h;
  std::memcpy(&h, &f, sizeof(h));
  return h;
#else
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
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
  }
  uint32_t half_m = (mant + 0x1000u) >> 13;
  if (half_m == 0x400u) {
    half_m = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
#endif
}

struct ThreadPoolPolicy {
  bool android_two_cpu_override = false;
  uint32_t android_arm64_spin_us = 0;
};

// Low-jitter persistent thread pool for 18M-50M CPU GEMM/GEMV parallelization.
// Workers spin briefly between layers (zero OS wakeup jitter inside a forward pass) then park on a
// condition variable so idle keyboard sessions consume zero CPU/battery.
class SylmThreadPool {
 public:
  using ChunkTaskFn = void (*)(void*, uint32_t, uint32_t);

  static void configure(ThreadPoolPolicy policy);
  static ThreadPoolPolicy current_policy();
  static SylmThreadPool& instance();

  uint32_t num_threads() const;

  void parallel_for_chunks_raw(uint32_t total_units, uint32_t min_units_per_thread,
                               uint32_t max_threads, ChunkTaskFn fn, void* ctx);

  template <typename Fn>
  void parallel_for_chunks(uint32_t total_units, uint32_t min_units_per_thread,
                           uint32_t max_threads, Fn&& fn) {
    parallel_for_chunks_raw(
        total_units, min_units_per_thread, max_threads,
        [](void* raw, uint32_t begin, uint32_t end) {
          (*static_cast<std::remove_reference_t<Fn>*>(raw))(begin, end);
        },
        &fn);
  }

  template <typename Fn>
  void parallel_for_chunks(uint32_t total_units, uint32_t min_units_per_thread, Fn&& fn) {
    parallel_for_chunks(total_units, min_units_per_thread, num_threads(), std::forward<Fn>(fn));
  }

 private:
  struct Impl;
  SylmThreadPool();
  Impl* impl_;
};

#if defined(SYLM_RUNTIME_DOTPROD)
bool cpu_has_dotprod();
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
inline bool cpu_has_i8mm() { return true; }
#elif defined(SYLM_RUNTIME_I8MM)
bool cpu_has_i8mm();
#endif

float quantize_act(const float* x, int8_t* qx, uint32_t n);
void quantize_batch(const float* x_all, uint32_t N, uint32_t cols, int8_t* qx_all, float* xs_all,
                    int8_t* xpack_i8mm = nullptr);

float dot_q8_row(const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale,
                 const float* x_fp32, uint32_t cols);

float dot_q4_g32_row(const uint8_t* w_row, const QMatrix& mat, size_t base, const int8_t* qx,
                     float x_scale, const float* x_fp32, uint32_t cols);

void matvec_q_prequant(const QMatrix& mat, const float* x, const int8_t* qx, float x_scale,
                       float* out);

float matvec_q(const QMatrix& mat, const float* x, int8_t* qx_scratch, float* out);

void matmul_q_batch_prequant(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                             const float* xs_all, uint32_t N, float* out_all,
                             const int8_t* xpack_i8mm = nullptr);

#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
// Flipping the nibble sign bit converts offset binary to two's complement.
// Keep the sign in bit 7 and remove the factor of 16 after the integer dot.
__attribute__((target("dotprod"))) inline int32x4_t dot_q4_shifted(const uint8_t* w,
                                                                     const int8_t* x) {
  const auto packed = veorq_u8(vld1q_u8(w), vdupq_n_u8(0x88));
  const auto lo = vreinterpretq_s8_u8(vshlq_n_u8(packed, 4));
  const auto hi = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0xf0)));
  const auto acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x));
  return vdotq_s32(acc, hi, vld1q_s8(x + 16));
}

__attribute__((target("dotprod"))) inline float32x2_t accumulate_q4_groups(
    float32x2_t sums, const uint8_t* w, const int8_t* q, uint16x4_t bits) {
  const auto a = dot_q4_shifted(w, q);
  const auto b = dot_q4_shifted(w + 16, q + 32);
  const auto c = dot_q4_shifted(w + 32, q + 64);
  const auto d = dot_q4_shifted(w + 48, q + 96);
  const auto dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
  const auto f = vcvtq_n_f32_s32(dots, 4);
  const auto s = vcvt_f32_f16(vreinterpret_f16_u16(bits));
  // The causal prefill kernel uses the same even/odd accumulation order.
  sums = vfma_f32(sums, vget_low_f32(f), vget_low_f32(s));
  return vfma_f32(sums, vget_high_f32(f), vget_high_f32(s));
}

__attribute__((target("dotprod"))) inline float dot_q4_four_groups(
    const uint8_t* w, const QMatrix& mat, size_t base, const int8_t* x, float scale,
    uint32_t cols) {
  const uint16_t* scales = mat.scales_f16 + base;
  float32x2_t sums = vdup_n_f32(0.f);
  if (mat.has_scale_delta) {
    // Widen eight signed differences in registers and reconstruct the exact
    // half bits before conversion. No expanded copy outlives the dot product.
    const auto* delta = mat.scale_delta + base;
    uint32_t k = 0;
    for (; k + 256 <= cols; k += 256) {
      const auto bits = vreinterpretq_s16_u16(vld1q_u16(scales + k / 32));
      const auto mixed = vreinterpretq_u16_s16(vaddw_s8(bits, vld1_s8(delta + k / 32)));
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vget_low_u16(mixed));
      sums = accumulate_q4_groups(sums, w + k / 2 + 64, x + k + 128, vget_high_u16(mixed));
    }
    if (k < cols) {
      int8x8_t tail = vdup_n_s8(0);
      std::memcpy(&tail, delta + k / 32, 4);
      const auto bits = vreinterpret_s16_u16(vld1_u16(scales + k / 32));
      const auto mixed = vadd_s16(bits, vget_low_s16(vmovl_s8(tail)));
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vreinterpret_u16_s16(mixed));
    }
  } else {
    for (uint32_t k = 0; k < cols; k += 128)
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vld1_u16(scales + k / 32));
  }
  return vaddv_f32(sums) * scale;
}

void matmul_q4_dotprod_fallback_range(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                                      const float* xs_all, uint32_t N, uint32_t r_begin,
                                      uint32_t r_end, float* out_all);
#endif

#if defined(SYLM_RUNTIME_DOTPROD)
float dot_q8_row_dotprod(const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale,
                         uint32_t cols);
void dot_q8_2rows_dotprod(const int8_t* w0, float s0, const int8_t* w1, float s1, const int8_t* qx,
                          float x_scale, uint32_t cols, float* o0, float* o1);
float dot_q4_g32_row_dotprod(const uint8_t* w_row, const QMatrix& mat, size_t base,
                             const int8_t* qx, float x_scale, uint32_t cols);
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
void pack_activations_i8mm(const int8_t* qx_all, uint32_t N, uint32_t C, int8_t* xpack);

// Rounding before the next quantization can alter a whole transcription.
// Causal prefill therefore follows the two partial sums used by a single row.
template <bool Causal>
struct BlockSum {
  float32x4_t even = vdupq_n_f32(0.f), odd = vdupq_n_f32(0.f);
  void add(uint32_t group, int32x4_t dot, float32x4_t scale) {
    if (Causal && (group & 1))
      odd = vfmaq_f32(odd, vcvtq_f32_s32(dot), scale);
    else
      even = vfmaq_f32(even, vcvtq_f32_s32(dot), scale);
  }
  float32x4_t finish(float32x4_t scales) const {
    return vmulq_f32(Causal ? vaddq_f32(even, odd) : even, scales);
  }
};

template <bool Delta>
inline uint16x4_t q4_scale_bits(const QMatrix& mat, size_t offset) {
  auto bits = vld1_u16(mat.scales_f16 + offset);
  if constexpr (Delta) {
    int8x8_t d = vdup_n_s8(0);
    std::memcpy(&d, mat.scale_delta + offset, 4);
    bits = vadd_u16(bits, vreinterpret_u16_s16(vget_low_s16(vmovl_s8(d))));
  }
  return bits;
}

template <bool Delta>
inline float32x4_t q4_scales_shifted(const QMatrix& mat, size_t offset) {
  const auto bits = q4_scale_bits<Delta>(mat, offset);
  // Leave the signed nibbles in the upper half of each byte.
  return vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(bits)), 1.f / 16);
}

// Unpack two rows once per window. All four 8-byte chunks stay in the
// same lane order as the interleaved activation pairs.
struct Q4RowPair {
  alignas(16) int8_t weights[2 * kMaxBatchedCols];
  float32x4_t scales[kMaxBatchedCols / 32];

  template <bool Wide = false>
  void unpack(const QMatrix& mat, uint32_t row) {
    const uint32_t groups = mat.cols / 32;
    const auto* a = mat.data + size_t(mat.cols / 2) * row;
    const auto* b = a + mat.cols / 2;
    const auto decode = [&](uint32_t g) {
      const auto pa = veorq_u8(vld1q_u8(a + g * 16), vdupq_n_u8(0x88));
      const auto pb = veorq_u8(vld1q_u8(b + g * 16), vdupq_n_u8(0x88));
      const auto lo =
          vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(pa), vreinterpretq_u64_u8(pb)));
      const auto hi =
          vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(pa), vreinterpretq_u64_u8(pb)));
      auto* dst = weights + g * 64;
      vst1q_s8(dst, vreinterpretq_s8_u8(vshlq_n_u8(lo, 4)));
      vst1q_s8(dst + 16, vreinterpretq_s8_u8(vshlq_n_u8(hi, 4)));
      vst1q_s8(dst + 32, vreinterpretq_s8_u8(vandq_u8(lo, vdupq_n_u8(0xf0))));
      vst1q_s8(dst + 48, vreinterpretq_s8_u8(vandq_u8(hi, vdupq_n_u8(0xf0))));
    };
    if constexpr (Wide) {
      for (uint32_t g = 0; g < groups; g += 4) {
        const auto read = [&](size_t pos) {
          return mat.has_scale_delta ? q4_scales_shifted<true>(mat, pos)
                                     : q4_scales_shifted<false>(mat, pos);
        };
        const size_t pos = size_t(groups) * row + g;
        const auto x = read(pos), y = read(pos + groups);
        const auto lo = vzip1q_f32(x, y), hi = vzip2q_f32(x, y);
        scales[g] = vzip1q_f32(lo, lo);
        scales[g + 1] = vzip2q_f32(lo, lo);
        scales[g + 2] = vzip1q_f32(hi, hi);
        scales[g + 3] = vzip2q_f32(hi, hi);
        for (unsigned i = 0; i < 4; ++i) decode(g + i);
      }
      return;
    }
    for (uint32_t g = 0; g < groups; ++g) {
      decode(g);
      const size_t pos = size_t(groups) * row + g;
      const float s0 = read_scale(mat, pos);
      const float s1 = read_scale(mat, pos + groups);
      scales[g] = vcombine_f32(vdup_n_f32(s0 / 16.f), vdup_n_f32(s1 / 16.f));
    }
  }
};

// A tile uses the same activation loads for up to four output rows, and
// the same weights for up to four frames. Keep the sums in registers.
template <bool Causal, unsigned Rows, unsigned Pairs>
SYLM_I8MM_ATTR inline void project_q4_tile(const Q4RowPair* packed, const int8_t* x,
                                           const float* xs, uint32_t cols, uint32_t stride,
                                           float* out) {
  BlockSum<Causal> sums[Rows][Pairs];
  for (uint32_t g = 0; g < cols / 32; ++g) {
    int32x4_t dots[Rows][Pairs] = {};
    for (uint32_t k = 0; k < 4; ++k) {
      int8x16_t activations[Pairs];
      for (unsigned p = 0; p < Pairs; ++p)
        activations[p] = vld1q_s8(x + (Pairs == 3 ? 16 * ((4 * g + k) * Pairs + p)
                                                  : p * 2 * cols + 64 * g + 16 * k));
      for (unsigned r = 0; r < Rows; ++r) {
        const auto w = vld1q_s8(packed[r].weights + 64 * g + 16 * k);
        for (unsigned p = 0; p < Pairs; ++p)
          dots[r][p] = vmmlaq_s32(dots[r][p], w, activations[p]);
      }
    }
    for (unsigned r = 0; r < Rows; ++r)
      for (unsigned p = 0; p < Pairs; ++p) sums[r][p].add(g, dots[r][p], packed[r].scales[g]);
  }
  for (unsigned p = 0; p < Pairs; ++p) {
    const auto gain = vld1_f32(xs + 2 * p);
    for (unsigned r = 0; r < Rows; ++r) {
      const auto v = sums[r][p].finish(vcombine_f32(gain, gain));
      const auto z = vuzp_f32(vget_low_f32(v), vget_high_f32(v));
      auto* o = out + 2 * r + size_t(p) * 2 * stride;
      vst1_f32(o, z.val[0]);
      vst1_f32(o + stride, z.val[1]);
    }
  }
}

template <bool Causal = false>
void matmul_q4_i8mm_range(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                          const int8_t* xpack, const float* xs_all, uint32_t N, uint32_t r_begin,
                          uint32_t r_end, float* out_all);

template <bool Causal = false>
void matmul_q4_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                    const int8_t* xpack, const float* xs_all, uint32_t N, float* out_all);

template <bool Causal = false>
void matmul_q8_i8mm_range(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                          const int8_t* xpack, const float* xs_all, uint32_t N, uint32_t r_begin,
                          uint32_t r_end, float* out_all);

template <bool Causal = false>
void matmul_q8_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                    const int8_t* xpack, const float* xs_all, uint32_t N, float* out_all);
#endif

}  // namespace songyan::quant
