// Zero-dependency C++20 + ARM NEON (vdotq_s32) dual-mode inference runtime for SongyanLM.
// Supports both .sylm v1 (INT8) and .sylm v2 (Native QAT-INT4 group-32 + Causal Conv1d + QK-Norm).
// Designed for static linking into songyan-ios (RimeKit) and songyan-android (libsongyan_rime.so).

#include "songyan_lm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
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
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__linux__) && !defined(__ARM_FEATURE_DOTPROD)
#include <sys/auxv.h>
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#define SYLM_RUNTIME_DOTPROD 1
#endif

namespace {

constexpr size_t kHeaderSize = 128;
constexpr size_t kAlign = 64;
constexpr uint32_t kBosId = 1;
constexpr uint32_t kByteOffset = 4;
constexpr uint32_t kBaseVocabStart = 260;

constexpr uint32_t kFlagUseConv1d = 1u << 1;
constexpr uint32_t kFlagUseQkNorm = 1u << 2;
constexpr uint32_t kFlagQuantInt4G32 = 1u << 3;
constexpr uint32_t kFlagUseValueResidual = 1u << 4;
constexpr uint32_t kFlagFp16Scales = 1u << 5;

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

inline float read_scale(const float* scales_f32, const uint16_t* scales_f16, uint32_t idx) {
  return scales_f16 ? fp16_to_fp32(scales_f16[idx]) : scales_f32[idx];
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

inline size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

struct Header {
  char magic[4];
  uint32_t version;
  uint32_t vocab_size;
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t d_ff;
  uint32_t max_seq_len;
  uint32_t flags;
  float rope_theta;
  float rms_norm_eps;
  uint64_t tok_offset;
  uint64_t tok_size;
  uint64_t weights_offset;
  uint32_t conv_kernel;
  uint32_t qat_group_size;
};

struct QMatrix {
  const uint8_t* data = nullptr;        // int8_t* for INT8, packed uint8_t* for INT4-g32
  const float* scales = nullptr;        // [rows] for INT8, [rows * (cols / group_size)] for INT4-g32 (fp32)
  const uint16_t* scales_f16 = nullptr; // [rows * (cols / group_size)] for INT4-g32 (fp16)
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t group_size = 32;
  bool is_int4 = false;
};

struct LayerWeights {
  const float* attn_norm = nullptr;
  const float* local_conv = nullptr;  // [d_model * conv_kernel] if kFlagUseConv1d
  QMatrix wq;
  QMatrix wk;
  QMatrix wv;
  QMatrix wo;
  const float* q_norm = nullptr;  // [head_dim] if kFlagUseQkNorm
  const float* k_norm = nullptr;  // [head_dim] if kFlagUseQkNorm
  float v_res_alpha = 0.0f;       // blend weight with layer-0 v0 if kFlagUseValueResidual && l > 0
  const float* ffn_norm = nullptr;
  QMatrix w_gate;
  QMatrix w_up;
  QMatrix w_down;
};

inline float quantize_act(const float* x, int8_t* qx, uint32_t n) {
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    float a = std::fabs(x[i]);
    if (a > max_abs) max_abs = a;
  }
  float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
  float inv = 1.0f / scale;
  for (uint32_t i = 0; i < n; ++i) {
    int v = static_cast<int>(std::lrintf(x[i] * inv));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    qx[i] = static_cast<int8_t>(v);
  }
  return scale;
}

#if defined(SYLM_RUNTIME_DOTPROD)
inline bool cpu_has_dotprod() {
  static const bool has_dp = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
  return has_dp;
}

__attribute__((target("dotprod"))) inline float dot_q8_row_dotprod(
    const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale, uint32_t cols) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
    acc1 = vdotq_s32(acc1, vld1q_s8(w_row + i + 16), vld1q_s8(qx + i + 16));
  }
  for (; i + 16 <= cols; i += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
}

__attribute__((target("dotprod"))) inline void dot_q8_2rows_dotprod(
    const int8_t* w0, float s0, const int8_t* w1, float s1, const int8_t* qx, float x_scale,
    uint32_t cols, float* o0, float* o1) {
  int32x4_t a00 = vdupq_n_s32(0);
  int32x4_t a01 = vdupq_n_s32(0);
  int32x4_t a10 = vdupq_n_s32(0);
  int32x4_t a11 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    int8x16_t x0 = vld1q_s8(qx + i);
    int8x16_t x1 = vld1q_s8(qx + i + 16);
    a00 = vdotq_s32(a00, vld1q_s8(w0 + i), x0);
    a01 = vdotq_s32(a01, vld1q_s8(w0 + i + 16), x1);
    a10 = vdotq_s32(a10, vld1q_s8(w1 + i), x0);
    a11 = vdotq_s32(a11, vld1q_s8(w1 + i + 16), x1);
  }
  for (; i + 16 <= cols; i += 16) {
    int8x16_t x0 = vld1q_s8(qx + i);
    a00 = vdotq_s32(a00, vld1q_s8(w0 + i), x0);
    a10 = vdotq_s32(a10, vld1q_s8(w1 + i), x0);
  }
  int32_t sum0 = vaddvq_s32(vaddq_s32(a00, a01));
  int32_t sum1 = vaddvq_s32(vaddq_s32(a10, a11));
  for (; i < cols; ++i) {
    sum0 += static_cast<int32_t>(w0[i]) * static_cast<int32_t>(qx[i]);
    sum1 += static_cast<int32_t>(w1[i]) * static_cast<int32_t>(qx[i]);
  }
  *o0 = static_cast<float>(sum0) * (s0 * x_scale);
  *o1 = static_cast<float>(sum1) * (s1 * x_scale);
}

__attribute__((target("dotprod"))) inline float dot_q4_g32_row_dotprod(
    const uint8_t* w_row, const float* w_scales, const uint16_t* w_scales_f16, const int8_t* qx,
    float x_scale, uint32_t cols) {
  const uint32_t n_groups = cols / 32;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum0 = 0.0f;
  float row_sum1 = 0.0f;
  uint32_t g = 0;
  for (; g + 1 < n_groups; g += 2) {
    uint8x16_t p0 = vld1q_u8(w_row + g * 16);
    uint8x16_t p1 = vld1q_u8(w_row + (g + 1) * 16);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(qx + g * 32));
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(qx + (g + 1) * 32));
    acc0 = vdotq_s32(acc0, w0_hi, vld1q_s8(qx + g * 32 + 16));
    acc1 = vdotq_s32(acc1, w1_hi, vld1q_s8(qx + (g + 1) * 32 + 16));

    row_sum0 += static_cast<float>(vaddvq_s32(acc0)) * read_scale(w_scales, w_scales_f16, g);
    row_sum1 += static_cast<float>(vaddvq_s32(acc1)) * read_scale(w_scales, w_scales_f16, g + 1);
  }
  for (; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(qx + g * 32));
    acc = vdotq_s32(acc, w_hi, vld1q_s8(qx + g * 32 + 16));
    row_sum0 += static_cast<float>(vaddvq_s32(acc)) * read_scale(w_scales, w_scales_f16, g);
  }
  return (row_sum0 + row_sum1) * x_scale;
}
#endif

inline float dot_q8_row(const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale,
                        const float* x_fp32, uint32_t cols) {
#if defined(__ARM_FEATURE_DOTPROD)
  (void)x_fp32;
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
    acc1 = vdotq_s32(acc1, vld1q_s8(w_row + i + 16), vld1q_s8(qx + i + 16));
  }
  for (; i + 16 <= cols; i += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#elif defined(__ARM_NEON)
  (void)x_fp32;
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 15 < cols; i += 16) {
    int8x16_t vw = vld1q_s8(w_row + i);
    int8x16_t vx = vld1q_s8(qx + i);
    int16x8_t p_lo = vmull_s8(vget_low_s8(vw), vget_low_s8(vx));
    int16x8_t p_hi = vmull_s8(vget_high_s8(vw), vget_high_s8(vx));
    acc0 = vpadalq_s16(acc0, p_lo);
    acc1 = vpadalq_s16(acc1, p_hi);
  }
  int32x4_t acc_sum = vaddq_s32(acc0, acc1);
#if defined(__aarch64__)
  int32_t sum = vaddvq_s32(acc_sum);
#else
  int32x2_t pair = vadd_s32(vget_low_s32(acc_sum), vget_high_s32(acc_sum));
  pair = vpadd_s32(pair, pair);
  int32_t sum = vget_lane_s32(pair, 0);
#endif
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#elif defined(__AVX2__)
  (void)x_fp32;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + i));
    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + i));
    __m256i aw = _mm256_sign_epi8(vw, vw);
    __m256i sx = _mm256_sign_epi8(vx, vw);
    __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones16));
  }
  __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s4 = _mm_hadd_epi32(s4, s4);
  s4 = _mm_hadd_epi32(s4, s4);
  int32_t sum = _mm_cvtsi128_si32(s4);
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#else
  (void)qx;
  (void)x_scale;
  float sum = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) {
    sum += static_cast<float>(w_row[i]) * x_fp32[i];
  }
  return sum * w_scale;
#endif
}

// High-speed ARM NEON Group-32 INT4 GEMV (vdotq_s32 on ARMv8.2+ dotprod, vmull_s8 on ARMv8.0).
inline float dot_q4_g32_row(const uint8_t* w_row, const float* w_scales,
                            const uint16_t* w_scales_f16, const int8_t* qx, float x_scale,
                            const float* x_fp32, uint32_t cols) {
  const uint32_t n_groups = cols / 32;
#if defined(__ARM_FEATURE_DOTPROD)
  (void)x_fp32;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum0 = 0.0f;
  float row_sum1 = 0.0f;
  uint32_t g = 0;
  for (; g + 1 < n_groups; g += 2) {
    uint8x16_t p0 = vld1q_u8(w_row + g * 16);
    uint8x16_t p1 = vld1q_u8(w_row + (g + 1) * 16);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(qx + g * 32));
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(qx + (g + 1) * 32));
    acc0 = vdotq_s32(acc0, w0_hi, vld1q_s8(qx + g * 32 + 16));
    acc1 = vdotq_s32(acc1, w1_hi, vld1q_s8(qx + (g + 1) * 32 + 16));

    row_sum0 += static_cast<float>(vaddvq_s32(acc0)) * read_scale(w_scales, w_scales_f16, g);
    row_sum1 += static_cast<float>(vaddvq_s32(acc1)) * read_scale(w_scales, w_scales_f16, g + 1);
  }
  for (; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(qx + g * 32));
    acc = vdotq_s32(acc, w_hi, vld1q_s8(qx + g * 32 + 16));
    row_sum0 += static_cast<float>(vaddvq_s32(acc)) * read_scale(w_scales, w_scales_f16, g);
  }
  return (row_sum0 + row_sum1) * x_scale;
#elif defined(__ARM_NEON)
  (void)x_fp32;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int8x16_t x_lo = vld1q_s8(qx + g * 32);
    int8x16_t x_hi = vld1q_s8(qx + g * 32 + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
    int16x8_t p1 = vmull_s8(vget_high_s8(w_lo), vget_high_s8(x_lo));
    p0 = vmlal_s8(p0, vget_low_s8(w_hi), vget_low_s8(x_hi));
    p1 = vmlal_s8(p1, vget_high_s8(w_hi), vget_high_s8(x_hi));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
#if defined(__aarch64__)
    int32_t gsum = vaddvq_s32(acc);
#else
    int32x2_t pair = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    pair = vpadd_s32(pair, pair);
    int32_t gsum = vget_lane_s32(pair, 0);
#endif
    row_sum += static_cast<float>(gsum) * read_scale(w_scales, w_scales_f16, g);
  }
  return row_sum * x_scale;
#elif defined(__AVX2__)
  (void)x_fp32;
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i bias8 = _mm256_set1_epi8(8);
  const __m256i ones16 = _mm256_set1_epi16(1);
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + g * 16));
    __m128i lo = _mm_and_si128(packed, mask0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);
    __m256i w32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), bias8);
    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + g * 32));
    __m256i aw = _mm256_sign_epi8(w32, w32);
    __m256i sx = _mm256_sign_epi8(x32, w32);
    __m256i acc = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s4 = _mm_hadd_epi32(s4, s4);
    s4 = _mm_hadd_epi32(s4, s4);
    row_sum += static_cast<float>(_mm_cvtsi128_si32(s4)) * read_scale(w_scales, w_scales_f16, g);
  }
  return row_sum * x_scale;
#else
  (void)qx;
  (void)x_scale;
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint8_t* p = w_row + g * 16;
    const float* xg = x_fp32 + g * 32;
    float gsum = 0.0f;
    for (uint32_t j = 0; j < 16; ++j) {
      int w_lo = static_cast<int>(p[j] & 0x0F) - 8;
      int w_hi = static_cast<int>(p[j] >> 4) - 8;
      gsum += static_cast<float>(w_lo) * xg[j] + static_cast<float>(w_hi) * xg[j + 16];
    }
    row_sum += gsum * read_scale(w_scales, w_scales_f16, g);
  }
  return row_sum;
#endif
}

inline void matvec_q(const QMatrix& mat, const float* x, int8_t* qx_scratch, float* out) {
  float x_scale = 1.0f;
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
  x_scale = quantize_act(x, qx_scratch, mat.cols);
#endif
#if defined(SYLM_RUNTIME_DOTPROD)
  const bool use_dp = cpu_has_dotprod();
#endif
  if (mat.is_int4) {
    const uint32_t n_groups = mat.cols / 32;
    const size_t row_bytes = mat.cols / 2;
#if defined(SYLM_RUNTIME_DOTPROD)
    if (use_dp) {
      for (uint32_t r = 0; r < mat.rows; ++r) {
        const float* sf32 = mat.scales ? (mat.scales + static_cast<size_t>(r) * n_groups) : nullptr;
        const uint16_t* sf16 =
            mat.scales_f16 ? (mat.scales_f16 + static_cast<size_t>(r) * n_groups) : nullptr;
        out[r] = dot_q4_g32_row_dotprod(mat.data + static_cast<size_t>(r) * row_bytes, sf32, sf16,
                                        qx_scratch, x_scale, mat.cols);
      }
      return;
    }
#endif
    for (uint32_t r = 0; r < mat.rows; ++r) {
      const float* sf32 = mat.scales ? (mat.scales + static_cast<size_t>(r) * n_groups) : nullptr;
      const uint16_t* sf16 =
          mat.scales_f16 ? (mat.scales_f16 + static_cast<size_t>(r) * n_groups) : nullptr;
      out[r] = dot_q4_g32_row(mat.data + static_cast<size_t>(r) * row_bytes, sf32, sf16, qx_scratch,
                              x_scale, x, mat.cols);
    }
  } else {
    const int8_t* idata = reinterpret_cast<const int8_t*>(mat.data);
#if defined(SYLM_RUNTIME_DOTPROD)
    if (use_dp) {
      uint32_t r = 0;
      for (; r + 1 < mat.rows; r += 2) {
        dot_q8_2rows_dotprod(idata + static_cast<size_t>(r) * mat.cols, mat.scales[r],
                             idata + static_cast<size_t>(r + 1) * mat.cols, mat.scales[r + 1],
                             qx_scratch, x_scale, mat.cols, &out[r], &out[r + 1]);
      }
      for (; r < mat.rows; ++r) {
        out[r] = dot_q8_row_dotprod(idata + static_cast<size_t>(r) * mat.cols, mat.scales[r],
                                    qx_scratch, x_scale, mat.cols);
      }
      return;
    }
#endif
    for (uint32_t r = 0; r < mat.rows; ++r) {
      out[r] = dot_q8_row(idata + static_cast<size_t>(r) * mat.cols, mat.scales[r], qx_scratch,
                          x_scale, x, mat.cols);
    }
  }
}

inline void rms_norm(const float* x, const float* w, float eps, uint32_t dim, float* out) {
  float ss = 0.0f;
  for (uint32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  for (uint32_t i = 0; i < dim; ++i) out[i] = x[i] * inv * w[i];
}

inline void apply_rope_vec(float* vec, uint32_t n_heads, uint32_t head_dim, const float* cos_row,
                           const float* sin_row) {
  uint32_t half = head_dim / 2;
  for (uint32_t h = 0; h < n_heads; ++h) {
    float* v = vec + h * head_dim;
    for (uint32_t i = 0; i < half; ++i) {
      float e = v[2 * i];
      float o = v[2 * i + 1];
      float c = cos_row[i];
      float s = sin_row[i];
      v[2 * i] = e * c - o * s;
      v[2 * i + 1] = e * s + o * c;
    }
  }
}

}  // namespace

struct sylm_model {
  void* mmap_ptr = nullptr;
  size_t mmap_size = 0;
  Header hdr{};
  uint32_t head_dim = 0;
  uint32_t kv_dim = 0;
  bool use_conv1d = false;
  bool use_qk_norm = false;
  bool use_int4 = false;
  bool use_value_residual = false;
  bool use_fp16_scales = false;

  QMatrix tok_emb;
  std::vector<LayerWeights> layers;
  const float* final_norm = nullptr;

  std::vector<float> rope_cos;
  std::vector<float> rope_sin;

  std::vector<std::string> id_to_bytes;
  std::unordered_map<std::string, uint32_t> ascii_map;
  std::unordered_map<std::string, uint32_t> unicode_map;
  size_t max_ascii_len = 1;

  ~sylm_model() {
#if defined(_WIN32)
    if (mmap_ptr) {
      UnmapViewOfFile(mmap_ptr);
    }
#else
    if (mmap_ptr && mmap_ptr != MAP_FAILED) {
      munmap(mmap_ptr, mmap_size);
    }
#endif
  }

  std::vector<uint32_t> encode(std::string_view text, bool add_bos) const {
    std::vector<uint32_t> out;
    out.reserve(text.size() / 2 + 2);
    if (add_bos) out.push_back(kBosId);

    const uint8_t* raw = reinterpret_cast<const uint8_t*>(text.data());
    size_t n = text.size();
    size_t i = 0;

    while (i < n) {
      uint8_t b0 = raw[i];
      if (b0 < 0x80) {
        size_t limit = std::min(max_ascii_len, n - i);
        bool matched = false;
        for (size_t l = limit; l >= 2; --l) {
          std::string key(reinterpret_cast<const char*>(raw + i), l);
          auto it = ascii_map.find(key);
          if (it != ascii_map.end()) {
            out.push_back(it->second);
            i += l;
            matched = true;
            break;
          }
        }
        if (!matched) {
          out.push_back(kByteOffset + b0);
          i += 1;
        }
      } else {
        size_t seq_len = 1;
        if ((b0 & 0xE0) == 0xC0) seq_len = 2;
        else if ((b0 & 0xF0) == 0xE0) seq_len = 3;
        else if ((b0 & 0xF8) == 0xF0) seq_len = 4;

        if (i + seq_len <= n) {
          std::string key(reinterpret_cast<const char*>(raw + i), seq_len);
          auto it = unicode_map.find(key);
          if (it != unicode_map.end()) {
            out.push_back(it->second);
            i += seq_len;
            continue;
          }
        }
        out.push_back(kByteOffset + b0);
        i += 1;
      }
    }
    return out;
  }

  std::string decode(const std::vector<uint32_t>& ids) const {
    std::string s;
    for (uint32_t id : ids) {
      if (id >= kByteOffset && id < id_to_bytes.size()) {
        s.append(id_to_bytes[id]);
      }
    }
    return s;
  }
};

struct sylm_session {
  const sylm_model* model = nullptr;

  // FP16 KV and Conv1D caches: halves dirty RAM (critical for iOS Keyboard Extension Jetsam
  // limits) and lazily allocated on first inference so sylm_session_trim_memory() can release
  // them back to the OS immediately on memory pressure.
  std::vector<uint16_t> k_cache;
  std::vector<uint16_t> v_cache;
  std::vector<uint16_t> conv_hist;  // [n_layers * max_seq_len * d_model] if use_conv1d
  std::vector<uint32_t> cached_ids;
  std::vector<float> last_hidden;

  std::vector<float> x;
  std::vector<float> xb;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> v0;
  std::vector<float> attn_out;
  std::vector<float> attn_scores;
  std::vector<float> ffn_gate;
  std::vector<float> ffn_up;
  std::vector<float> logits;
  std::vector<int8_t> qx_scratch;

  explicit sylm_session(const sylm_model* m) : model(m) {
    const auto& h = m->hdr;
    last_hidden.resize(h.d_model, 0.0f);
    x.resize(h.d_model);
    xb.resize(h.d_model);
    q.resize(h.d_model);
    k.resize(m->kv_dim);
    v.resize(m->kv_dim);
    v0.resize(m->kv_dim);
    attn_out.resize(h.d_model);
    attn_scores.resize(h.max_seq_len);
    ffn_gate.resize(h.d_ff);
    ffn_up.resize(h.d_ff);
    logits.resize(h.vocab_size);
    qx_scratch.resize(std::max(h.d_model, h.d_ff));
  }

  void ensure_caches() {
    const auto& h = model->hdr;
    if (k_cache.empty()) {
      size_t kv_total = static_cast<size_t>(h.n_layers) * h.max_seq_len * model->kv_dim;
      k_cache.assign(kv_total, 0);
      v_cache.assign(kv_total, 0);
    }
    if (model->use_conv1d && conv_hist.empty()) {
      conv_hist.assign(static_cast<size_t>(h.n_layers) * h.max_seq_len * h.d_model, 0);
    }
  }

  void step_token(uint32_t token_id, uint32_t pos, float* out_hidden) {
    ensure_caches();
    const auto& h = model->hdr;
    const uint32_t D = h.d_model;
    const uint32_t H = h.n_heads;
    const uint32_t KVH = h.n_kv_heads;
    const uint32_t HD = model->head_dim;
    const uint32_t KVD = model->kv_dim;
    const uint32_t n_rep = H / KVH;

    // 1. Dequantize token embedding row (always INT8)
    const int8_t* erow = reinterpret_cast<const int8_t*>(model->tok_emb.data) +
                         static_cast<size_t>(token_id) * D;
    float escale = model->tok_emb.scales[token_id];
    for (uint32_t i = 0; i < D; ++i) x[i] = static_cast<float>(erow[i]) * escale;

    const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
    const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    // 2. Transformer layers
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      const auto& lw = model->layers[l];
      rms_norm(x.data(), lw.attn_norm, h.rms_norm_eps, D, xb.data());

      // Optional Causal Depthwise Conv1d (k=3) residual local n-gram mixer (FP16 history)
      if (model->use_conv1d) {
        size_t conv_layer_off = static_cast<size_t>(l) * h.max_seq_len * D;
        uint16_t* cur_c = conv_hist.data() + conv_layer_off + static_cast<size_t>(pos) * D;
        for (uint32_t d = 0; d < D; ++d) cur_c[d] = fp32_to_fp16(xb[d]);
        const uint16_t* prev1 = (pos >= 1) ? (cur_c - D) : nullptr;
        const uint16_t* prev2 = (pos >= 2) ? (cur_c - 2 * D) : nullptr;
        const float* cw = lw.local_conv;
        for (uint32_t d = 0; d < D; ++d) {
          float acc = cw[d * 3 + 2] * xb[d];
          if (prev1) acc += cw[d * 3 + 1] * fp16_to_fp32(prev1[d]);
          if (prev2) acc += cw[d * 3 + 0] * fp16_to_fp32(prev2[d]);
          xb[d] += acc;
        }
      }

      matvec_q(lw.wq, xb.data(), qx_scratch.data(), q.data());
      matvec_q(lw.wk, xb.data(), qx_scratch.data(), k.data());
      matvec_q(lw.wv, xb.data(), qx_scratch.data(), v.data());

      if (model->use_value_residual) {
        if (l == 0) {
          std::memcpy(v0.data(), v.data(), KVD * sizeof(float));
        } else {
          float a = lw.v_res_alpha;
          float b = 1.0f - a;
          for (uint32_t i = 0; i < KVD; ++i) v[i] = b * v[i] + a * v0[i];
        }
      }

      if (model->use_qk_norm) {
        for (uint32_t head = 0; head < H; ++head) {
          rms_norm(q.data() + head * HD, lw.q_norm, h.rms_norm_eps, HD, q.data() + head * HD);
        }
        for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
          rms_norm(k.data() + kvh * HD, lw.k_norm, h.rms_norm_eps, HD, k.data() + kvh * HD);
        }
      }

      apply_rope_vec(q.data(), H, HD, cos_row, sin_row);
      apply_rope_vec(k.data(), KVH, HD, cos_row, sin_row);

      size_t layer_off = static_cast<size_t>(l) * h.max_seq_len * KVD;
      uint16_t* k_dst = k_cache.data() + layer_off + static_cast<size_t>(pos) * KVD;
      uint16_t* v_dst = v_cache.data() + layer_off + static_cast<size_t>(pos) * KVD;
      for (uint32_t i = 0; i < KVD; ++i) {
        k_dst[i] = fp32_to_fp16(k[i]);
        v_dst[i] = fp32_to_fp16(v[i]);
      }

      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      for (uint32_t head = 0; head < H; ++head) {
        const float* qh = q.data() + head * HD;
        uint32_t kvh = head / n_rep;
        float max_s = -1e30f;
        for (uint32_t t = 0; t <= pos; ++t) {
          const uint16_t* kh = k_cache.data() + layer_off + static_cast<size_t>(t) * KVD + kvh * HD;
          float dot = 0.0f;
          for (uint32_t d = 0; d < HD; ++d) dot += qh[d] * fp16_to_fp32(kh[d]);
          float sc = dot * inv_sqrt_hd;
          attn_scores[t] = sc;
          if (sc > max_s) max_s = sc;
        }
        float sum_exp = 0.0f;
        for (uint32_t t = 0; t <= pos; ++t) {
          float e = std::exp(attn_scores[t] - max_s);
          attn_scores[t] = e;
          sum_exp += e;
        }
        float inv_sum = 1.0f / sum_exp;
        float* oh = attn_out.data() + head * HD;
        for (uint32_t t = 0; t <= pos; ++t) {
          float w = attn_scores[t] * inv_sum;
          const uint16_t* vh = v_cache.data() + layer_off + static_cast<size_t>(t) * KVD + kvh * HD;
          for (uint32_t d = 0; d < HD; ++d) oh[d] += w * fp16_to_fp32(vh[d]);
        }
      }

      matvec_q(lw.wo, attn_out.data(), qx_scratch.data(), xb.data());
      for (uint32_t i = 0; i < D; ++i) x[i] += xb[i];

      rms_norm(x.data(), lw.ffn_norm, h.rms_norm_eps, D, xb.data());
      matvec_q(lw.w_gate, xb.data(), qx_scratch.data(), ffn_gate.data());
      matvec_q(lw.w_up, xb.data(), qx_scratch.data(), ffn_up.data());
      for (uint32_t i = 0; i < h.d_ff; ++i) {
        float g = ffn_gate[i];
        ffn_gate[i] = (g / (1.0f + std::exp(-g))) * ffn_up[i];
      }
      matvec_q(lw.w_down, ffn_gate.data(), qx_scratch.data(), xb.data());
      for (uint32_t i = 0; i < D; ++i) x[i] += xb[i];
    }

    rms_norm(x.data(), model->final_norm, h.rms_norm_eps, D, out_hidden);
  }

  float score_single_token_sn(const float* hidden, uint32_t tid) {
    const uint32_t D = model->hdr.d_model;
    const int8_t* erow = reinterpret_cast<const int8_t*>(model->tok_emb.data) +
                         static_cast<size_t>(tid) * D;
    float escale = model->tok_emb.scales[tid];
    float dot = 0.0f;
    for (uint32_t i = 0; i < D; ++i) dot += hidden[i] * static_cast<float>(erow[i]);
    return dot * escale;
  }

  void compute_log_probs(const float* hidden, float* out_log_probs) {
    matvec_q(model->tok_emb, hidden, qx_scratch.data(), out_log_probs);
    const uint32_t V = model->hdr.vocab_size;
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) {
      if (out_log_probs[i] > max_l) max_l = out_log_probs[i];
    }
    float sum_e = 0.0f;
    for (uint32_t i = 0; i < V; ++i) sum_e += std::exp(out_log_probs[i] - max_l);
    float lse = max_l + std::log(sum_e);
    for (uint32_t i = 0; i < V; ++i) out_log_probs[i] -= lse;
  }
};

extern "C" {

SYLM_API sylm_model_t* sylm_model_load_mmap(const char* path) {
  if (!path) return nullptr;
  void* ptr = nullptr;
  size_t fsize = 0;
#if defined(_WIN32)
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wlen <= 0) return nullptr;
  std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
  HANDLE hfile = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hfile == INVALID_HANDLE_VALUE) return nullptr;
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(hfile, &li) || static_cast<size_t>(li.QuadPart) < kHeaderSize) {
    CloseHandle(hfile);
    return nullptr;
  }
  fsize = static_cast<size_t>(li.QuadPart);
  HANDLE hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(hfile);
  if (!hmap) return nullptr;
  ptr = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(hmap);
  if (!ptr) return nullptr;
#else
  int fd = open(path, O_RDONLY);
  if (fd < 0) return nullptr;
  struct stat st{};
  if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < kHeaderSize) {
    close(fd);
    return nullptr;
  }
  fsize = static_cast<size_t>(st.st_size);
  ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) return nullptr;
#endif

  auto model = std::make_unique<sylm_model>();
  model->mmap_ptr = ptr;
  model->mmap_size = fsize;

  std::memcpy(&model->hdr, ptr, sizeof(Header));
  const auto& h = model->hdr;
  if (std::memcmp(h.magic, "SYLM", 4) != 0 || (h.version != 1 && h.version != 2)) return nullptr;
  if (h.vocab_size < kBaseVocabStart || h.d_model == 0 || h.n_layers == 0 || h.n_heads == 0 ||
      h.n_kv_heads == 0 || (h.d_model % h.n_heads) != 0 || (h.n_heads % h.n_kv_heads) != 0) {
    return nullptr;
  }
  if (h.tok_offset + h.tok_size > fsize || h.weights_offset > fsize) return nullptr;

  model->head_dim = h.d_model / h.n_heads;
  model->kv_dim = h.n_kv_heads * model->head_dim;
  model->use_conv1d = (h.version >= 2) && ((h.flags & kFlagUseConv1d) != 0);
  model->use_qk_norm = (h.version >= 2) && ((h.flags & kFlagUseQkNorm) != 0);
  model->use_int4 = (h.version >= 2) && ((h.flags & kFlagQuantInt4G32) != 0);
  model->use_value_residual = (h.version >= 2) && ((h.flags & kFlagUseValueResidual) != 0);
  model->use_fp16_scales = (h.version >= 2) && ((h.flags & kFlagFp16Scales) != 0);
  uint32_t conv_k = (h.version >= 2 && h.conv_kernel > 0) ? h.conv_kernel : 3;
  uint32_t grp_sz = (h.version >= 2 && h.qat_group_size > 0) ? h.qat_group_size : 32;

  const uint8_t* base = static_cast<const uint8_t*>(ptr);
  const uint8_t* tok_ptr = base + h.tok_offset;
  size_t len_table_bytes = static_cast<size_t>(h.vocab_size) * sizeof(uint16_t);
  if (len_table_bytes > h.tok_size) return nullptr;

  std::vector<uint16_t> lens(h.vocab_size);
  std::memcpy(lens.data(), tok_ptr, len_table_bytes);
  size_t cur = len_table_bytes;
  model->id_to_bytes.resize(h.vocab_size);
  for (uint32_t i = 0; i < h.vocab_size; ++i) {
    if (cur + lens[i] > h.tok_size) return nullptr;
    std::string tok(reinterpret_cast<const char*>(tok_ptr + cur), lens[i]);
    cur += lens[i];
    if (i >= kBaseVocabStart && !tok.empty()) {
      bool all_ascii = true;
      for (unsigned char c : tok) {
        if (c >= 0x80) {
          all_ascii = false;
          break;
        }
      }
      if (all_ascii) {
        model->ascii_map[tok] = i;
        if (tok.size() > model->max_ascii_len) model->max_ascii_len = tok.size();
      } else {
        model->unicode_map[tok] = i;
      }
    }
    model->id_to_bytes[i] = std::move(tok);
  }

  size_t woff = h.weights_offset;
  auto take_bytes = [&](size_t bytes) -> const uint8_t* {
    woff = align_up(woff);
    if (woff + bytes > fsize) return nullptr;
    const uint8_t* p = base + woff;
    woff += bytes;
    return p;
  };
  auto take_fp32 = [&](size_t count) -> const float* {
    return reinterpret_cast<const float*>(take_bytes(count * sizeof(float)));
  };
  auto take_q8 = [&](uint32_t rows, uint32_t cols, QMatrix& out) -> bool {
    const uint8_t* d = take_bytes(static_cast<size_t>(rows) * cols);
    const float* s = take_fp32(rows);
    if (!d || !s) return false;
    out.data = d;
    out.scales = s;
    out.rows = rows;
    out.cols = cols;
    out.is_int4 = false;
    return true;
  };
  auto take_linear = [&](uint32_t rows, uint32_t cols, QMatrix& out) -> bool {
    if (!model->use_int4) return take_q8(rows, cols, out);
    if (cols % grp_sz != 0) return false;
    const uint8_t* d = take_bytes(static_cast<size_t>(rows) * (cols / 2));
    const size_t n_scales = static_cast<size_t>(rows) * (cols / grp_sz);
    if (!d) return false;
    if (model->use_fp16_scales) {
      const uint16_t* s16 = reinterpret_cast<const uint16_t*>(take_bytes(n_scales * sizeof(uint16_t)));
      if (!s16) return false;
      out.scales = nullptr;
      out.scales_f16 = s16;
    } else {
      const float* s = take_fp32(n_scales);
      if (!s) return false;
      out.scales = s;
      out.scales_f16 = nullptr;
    }
    out.data = d;
    out.rows = rows;
    out.cols = cols;
    out.group_size = grp_sz;
    out.is_int4 = true;
    return true;
  };

  if (!take_q8(h.vocab_size, h.d_model, model->tok_emb)) return nullptr;
  model->layers.resize(h.n_layers);
  for (uint32_t l = 0; l < h.n_layers; ++l) {
    auto& lw = model->layers[l];
    lw.attn_norm = take_fp32(h.d_model);
    if (!lw.attn_norm) return nullptr;
    if (model->use_conv1d) {
      lw.local_conv = take_fp32(static_cast<size_t>(h.d_model) * conv_k);
      if (!lw.local_conv) return nullptr;
    }
    if (!take_linear(h.d_model, h.d_model, lw.wq)) return nullptr;
    if (!take_linear(model->kv_dim, h.d_model, lw.wk)) return nullptr;
    if (!take_linear(model->kv_dim, h.d_model, lw.wv)) return nullptr;
    if (!take_linear(h.d_model, h.d_model, lw.wo)) return nullptr;
    if (model->use_qk_norm) {
      lw.q_norm = take_fp32(model->head_dim);
      lw.k_norm = take_fp32(model->head_dim);
      if (!lw.q_norm || !lw.k_norm) return nullptr;
    }
    if (model->use_value_residual && l > 0) {
      const float* alpha_p = take_fp32(1);
      if (!alpha_p) return nullptr;
      lw.v_res_alpha = *alpha_p;
    }
    lw.ffn_norm = take_fp32(h.d_model);
    if (!lw.ffn_norm) return nullptr;
    if (!take_linear(h.d_ff, h.d_model, lw.w_gate)) return nullptr;
    if (!take_linear(h.d_ff, h.d_model, lw.w_up)) return nullptr;
    if (!take_linear(h.d_model, h.d_ff, lw.w_down)) return nullptr;
  }
  model->final_norm = take_fp32(h.d_model);
  if (!model->final_norm) return nullptr;

  uint32_t half = model->head_dim / 2;
  model->rope_cos.resize(static_cast<size_t>(h.max_seq_len) * half);
  model->rope_sin.resize(static_cast<size_t>(h.max_seq_len) * half);
  for (uint32_t p = 0; p < h.max_seq_len; ++p) {
    for (uint32_t i = 0; i < half; ++i) {
      float freq = 1.0f / std::pow(h.rope_theta, static_cast<float>(2 * i) / model->head_dim);
      float ang = static_cast<float>(p) * freq;
      model->rope_cos[static_cast<size_t>(p) * half + i] = std::cos(ang);
      model->rope_sin[static_cast<size_t>(p) * half + i] = std::sin(ang);
    }
  }

  return model.release();
}

SYLM_API void sylm_model_free(sylm_model_t* model) { delete model; }

SYLM_API sylm_session_t* sylm_session_create(const sylm_model_t* model) {
  if (!model) return nullptr;
  return new sylm_session(model);
}

SYLM_API void sylm_session_free(sylm_session_t* session) { delete session; }

SYLM_API void sylm_session_trim_memory(sylm_session_t* session) {
  if (!session) return;
  session->cached_ids.clear();
  std::vector<uint16_t>().swap(session->k_cache);
  std::vector<uint16_t>().swap(session->v_cache);
  std::vector<uint16_t>().swap(session->conv_hist);
}

SYLM_API int sylm_session_set_context(sylm_session_t* session, const char* utf8_text,
                                      size_t byte_len) {
  if (!session || !session->model) return -1;
  std::string_view sv(utf8_text ? utf8_text : "", byte_len);
  auto ids = session->model->encode(sv, /*add_bos=*/true);

  const uint32_t max_ctx = session->model->hdr.max_seq_len - 32;
  if (ids.size() > max_ctx) {
    ids.erase(ids.begin(), ids.begin() + (ids.size() - max_ctx));
  }
  if (ids.empty()) ids.push_back(kBosId);

  size_t common = 0;
  size_t min_len = std::min(session->cached_ids.size(), ids.size());
  while (common < min_len && session->cached_ids[common] == ids[common]) {
    ++common;
  }

  if (common == ids.size() && common == session->cached_ids.size()) {
    return static_cast<int>(ids.size());
  }
  if (common == ids.size() && common > 0) {
    common = ids.size() - 1;
  }
  for (size_t pos = common; pos < ids.size(); ++pos) {
    session->step_token(ids[pos], static_cast<uint32_t>(pos), session->last_hidden.data());
  }
  session->cached_ids = std::move(ids);
  return static_cast<int>(session->cached_ids.size());
}

SYLM_API int sylm_score_candidates(sylm_session_t* session, const char* const* candidates_utf8,
                                   size_t candidate_count, float* out_scores, int length_norm) {
  if (!session || !session->model || !candidates_utf8 || !out_scores) return -1;
  if (candidate_count == 0) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = session->model->hdr.max_seq_len;
  const uint32_t avail = (max_seq > base_pos) ? (max_seq - base_pos) : 1;
  const uint32_t D = session->model->hdr.d_model;

  std::vector<std::vector<uint32_t>> encoded(candidate_count);
  std::vector<size_t> order(candidate_count);
  for (size_t c = 0; c < candidate_count; ++c) {
    order[c] = c;
    const char* cstr = candidates_utf8[c];
    if (cstr && cstr[0] != '\0') {
      encoded[c] = session->model->encode(cstr, /*add_bos=*/false);
      if (encoded[c].size() > avail) encoded[c].resize(avail);
    }
  }
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return encoded[a] < encoded[b]; });

  std::vector<uint32_t> cached_prefix;
  std::vector<std::vector<float>> prefix_hiddens;
  prefix_hiddens.push_back(session->last_hidden);

  for (size_t idx : order) {
    const auto& cids = encoded[idx];
    if (cids.empty()) {
      out_scores[idx] = -1e9f;
      continue;
    }
    const size_t need_prefix = cids.size() - 1;
    size_t lcp = 0;
    size_t max_lcp = std::min(need_prefix, cached_prefix.size());
    while (lcp < max_lcp && cids[lcp] == cached_prefix[lcp]) {
      ++lcp;
    }

    cached_prefix.resize(lcp);
    prefix_hiddens.resize(lcp + 1);
    for (size_t j = lcp; j < need_prefix; ++j) {
      std::vector<float> h_next(D);
      session->step_token(cids[j], base_pos + static_cast<uint32_t>(j), h_next.data());
      cached_prefix.push_back(cids[j]);
      prefix_hiddens.push_back(std::move(h_next));
    }

    float total = 0.0f;
    for (size_t j = 0; j < cids.size(); ++j) {
      total += session->score_single_token_sn(prefix_hiddens[j].data(), cids[j]);
    }
    if (length_norm) total /= static_cast<float>(cids.size());
    out_scores[idx] = total;
  }
  return 0;
}

}  // extern "C"

namespace {

inline bool is_ascii_word_char(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline std::string canonical_punct_key(const std::string& s) {
  if (s == "," || s == "，") return ",";
  if (s == "." || s == "。") return ".";
  if (s == "?" || s == "？") return "?";
  if (s == "!" || s == "！") return "!";
  if (s == ":" || s == "：") return ":";
  if (s == ";" || s == "；") return ";";
  return s;
}

int predict_next_impl(sylm_session_t* session, int beam_width, int max_steps, int top_k,
                      sylm_prediction_t* out_preds, bool allow_ascii_word_continuation) {
  if (!session || !session->model || !out_preds || top_k <= 0) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
  beam_width = std::clamp(beam_width, 1, 8);
  max_steps = std::clamp(max_steps, 1, 4);

  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = session->model->hdr.max_seq_len;
  if (base_pos + static_cast<uint32_t>(max_steps) >= max_seq) return 0;

  const uint32_t V = session->model->hdr.vocab_size;

  // After a committed English/ASCII word (e.g. "PR"), post-commit prediction should suggest
  // Chinese continuations or punctuation rather than broken mid-word fragments ("O", "O_").
  bool block_step0_ascii_word = false;
  if (!allow_ascii_word_continuation && !session->cached_ids.empty()) {
    uint32_t last_tid = session->cached_ids.back();
    if (last_tid < session->model->id_to_bytes.size()) {
      const std::string& last_s = session->model->id_to_bytes[last_tid];
      if (!last_s.empty() && is_ascii_word_char(static_cast<unsigned char>(last_s.back()))) {
        block_step0_ascii_word = true;
      }
    }
  }

  struct Beam {
    std::vector<uint32_t> seq;
    float score;
  };
  std::vector<Beam> all_results;

  session->compute_log_probs(session->last_hidden.data(), session->logits.data());
  auto is_bad_ime_token = [&](uint32_t tid, bool allow_punct, bool is_step0) -> bool {
    if (tid < kByteOffset) return true;
    const std::string& s = session->model->id_to_bytes[tid];
    if (s.empty()) return true;
    bool all_space = true;
    for (unsigned char c : s) {
      if (c == '\n' || c == '\r' || c == '\t') return true;
      if (c != ' ') all_space = false;
    }
    if (all_space) return true;
    if (is_step0 && block_step0_ascii_word &&
        is_ascii_word_char(static_cast<unsigned char>(s.front()))) {
      return true;
    }
    if (!allow_punct) {
      if (s == "，" || s == "。" || s == "！" || s == "？" || s == "、" || s == "；" ||
          s == "：" || s == "," || s == "." || s == "!" || s == "?" || s == ":" || s == ";" ||
          s == "-" || s == " ") {
        return true;
      }
    }
    return false;
  };
  for (uint32_t fid = 0; fid < V; ++fid) {
    if (is_bad_ime_token(fid, /*allow_punct=*/true, /*is_step0=*/true)) {
      session->logits[fid] = -1e9f;
    }
  }

  std::vector<uint32_t> idx(V);
  for (uint32_t i = 0; i < V; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + beam_width, idx.end(),
                    [&](uint32_t a, uint32_t b) { return session->logits[a] > session->logits[b]; });

  std::vector<Beam> beams;
  for (int b = 0; b < beam_width; ++b) {
    uint32_t tid = idx[b];
    if (session->logits[tid] <= -1e8f) continue;
    float lp = session->logits[tid];
    all_results.push_back({{tid}, lp});
    if (!is_bad_ime_token(tid, /*allow_punct=*/false, /*is_step0=*/true)) {
      beams.push_back({{tid}, lp});
    }
  }

  std::vector<float> tmp_h(session->model->hdr.d_model);
  // Expanding top-4 beams with 4 children each yields up to 16+ multi-token candidates
  // while saving ~33% of LM-head matvec work when beam_width >= 6.
  if (static_cast<int>(beams.size()) > 4) beams.resize(4);
  for (int step = 1; step < max_steps && !beams.empty(); ++step) {
    std::vector<Beam> next_beams;
    for (const auto& bm : beams) {
      for (size_t j = 0; j < bm.seq.size(); ++j) {
        session->step_token(bm.seq[j], base_pos + static_cast<uint32_t>(j), tmp_h.data());
      }
      session->compute_log_probs(tmp_h.data(), session->logits.data());
      for (uint32_t fid = 0; fid < V; ++fid) {
        if (is_bad_ime_token(fid, /*allow_punct=*/false, /*is_step0=*/false)) {
          session->logits[fid] = -1e9f;
        }
      }

      int expand = std::min(4, std::max(3, beam_width));
      std::partial_sort(
          idx.begin(), idx.begin() + expand, idx.end(),
          [&](uint32_t a, uint32_t b) { return session->logits[a] > session->logits[b]; });
      for (int e = 0; e < expand; ++e) {
        uint32_t tid = idx[e];
        if (session->logits[tid] <= -1e8f) continue;
        float ns = bm.score + session->logits[tid];
        auto nseq = bm.seq;
        nseq.push_back(tid);
        float norm_s = ns / std::pow(static_cast<float>(nseq.size()), 0.75f);
        all_results.push_back({nseq, norm_s});
        next_beams.push_back({std::move(nseq), ns});
      }
    }
    std::sort(next_beams.begin(), next_beams.end(),
              [](const Beam& a, const Beam& b) { return a.score > b.score; });
    if (static_cast<int>(next_beams.size()) > beam_width) next_beams.resize(beam_width);
    beams = std::move(next_beams);
  }

  std::sort(all_results.begin(), all_results.end(),
            [](const Beam& a, const Beam& b) { return a.score > b.score; });

  int written = 0;
  std::vector<std::string> seen;
  std::vector<std::string> seen_punct;
  for (const auto& r : all_results) {
    if (written >= top_k) break;
    std::string txt = session->model->decode(r.seq);
    if (txt.empty() || txt.size() >= sizeof(out_preds[0].text)) continue;
    if (std::find(seen.begin(), seen.end(), txt) != seen.end()) continue;
    std::string pkey = canonical_punct_key(txt);
    if (std::find(seen_punct.begin(), seen_punct.end(), pkey) != seen_punct.end()) continue;
    // Skip single-token strict prefixes of already-selected higher-scored multi-token candidates.
    if (r.seq.size() == 1) {
      bool is_prefix = false;
      for (const auto& prev : seen) {
        if (prev.size() > txt.size() && prev.compare(0, txt.size(), txt) == 0) {
          is_prefix = true;
          break;
        }
      }
      if (is_prefix) continue;
    }
    seen.push_back(txt);
    seen_punct.push_back(pkey);
    std::strncpy(out_preds[written].text, txt.c_str(), sizeof(out_preds[written].text) - 1);
    out_preds[written].text[sizeof(out_preds[written].text) - 1] = '\0';
    out_preds[written].score = r.score;
    ++written;
  }
  return written;
}

}  // namespace

extern "C" {

SYLM_API int sylm_predict_next(sylm_session_t* session, int beam_width, int max_steps, int top_k,
                               sylm_prediction_t* out_preds) {
  return predict_next_impl(session, beam_width, max_steps, top_k, out_preds,
                           /*allow_ascii_word_continuation=*/false);
}

SYLM_API int sylm_complete_prefix(sylm_session_t* session, const char* prefix_utf8,
                                  size_t prefix_len, int max_steps, int top_k,
                                  sylm_prediction_t* out_preds) {
  if (!session || !session->model || !prefix_utf8 || prefix_len == 0 || !out_preds) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
  auto saved_ids = session->cached_ids;
  auto saved_hidden = session->last_hidden;

  auto pids = session->model->encode(std::string_view(prefix_utf8, prefix_len), /*add_bos=*/false);
  uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  if (base_pos + pids.size() + 4 >= session->model->hdr.max_seq_len) return 0;

  for (size_t i = 0; i < pids.size(); ++i) {
    session->step_token(pids[i], base_pos + static_cast<uint32_t>(i), session->last_hidden.data());
    session->cached_ids.push_back(pids[i]);
  }
  int n = predict_next_impl(session, /*beam_width=*/4, max_steps, top_k, out_preds,
                            /*allow_ascii_word_continuation=*/true);
  session->cached_ids = std::move(saved_ids);
  session->last_hidden = std::move(saved_hidden);
  return n;
}

}  // extern "C"
