// Quantized speech/keyboard wrappers and speech-only ARM64 fast paths.
// Shared SIMD matrix kernels and SylmThreadPool live in quantized_core.cc.

#include "quantized.h"
#include "quantized_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

using namespace songyan::quant;
using songyan::QMatrix;

#if defined(SONGYAN_QUANT_KERNELS_ONLY)
[[maybe_unused]] const bool kConfiguredThreadPool = [] {
  ThreadPoolPolicy policy{};
  policy.android_two_cpu_override = true;
#if !defined(SONGYAN_KEYBOARD_ONLY)
  policy.android_arm64_spin_us = 20;
#endif
  SylmThreadPool::configure(policy);
  return true;
}();
#endif

#if (defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)) && \
    defined(SONGYAN_QUANT_KERNELS_ONLY) && !defined(SONGYAN_KEYBOARD_ONLY)
#define SYLM_SPEECH_ARM64 1

#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
// Multiple frames use the same weight rows. Keep four output channels
// together, retaining the single-token order of both scale factors.
__attribute__((target("dotprod"))) inline void project_q8_prefill(
    const QMatrix& m, const int8_t* q, const float* xs, uint32_t n, uint32_t first,
    uint32_t last, float* out) {
  const auto* data = reinterpret_cast<const int8_t*>(m.data);
  for (uint32_t r = first; r < last; r += 4) {
    const auto ws = vld1q_f32(m.scales+r);
    for (uint32_t b = 0; b < n; b += 4) {
      int32x4_t sums[4][4]{};
      for (uint32_t j = 0; j < m.cols; j += 16) {
        int8x16_t w[4];
        for (uint32_t k = 0; k < 4; ++k) w[k] = vld1q_s8(data+size_t(r+k)*m.cols+j);
        for (uint32_t t = 0; t < 4; ++t) {
          const auto x = vld1q_s8(q+size_t(b+t)*m.cols+j);
          for (uint32_t k = 0; k < 4; ++k)
            sums[t][k] = vdotq_s32(sums[t][k], w[k], x);
        }
      }
      for (uint32_t t = 0; t < 4; ++t) {
        const auto* s = sums[t];
        const auto dots = vpaddq_s32(vpaddq_s32(s[0],s[1]), vpaddq_s32(s[2],s[3]));
        const auto y = vmulq_f32(vcvtq_f32_s32(dots), vmulq_n_f32(ws, xs[b+t]));
        vst1q_f32(out+size_t(b+t)*m.rows+r, y);
      }
    }
  }
}

// Non-I8MM CPUs use the single-vector reduction for each hypothesis.
// Apply it to a shared group before moving to the next four scales.
template<unsigned Batch>
__attribute__((target("dotprod"))) void project_q4_small_batch(
    const QMatrix& mat, const int8_t* q, const float* xs, uint32_t first, uint32_t last, float* out) {
  const uint32_t cols = mat.cols, groups = cols/32;
  for (uint32_t r = first; r < last; ++r) {
    float32x2_t sums[Batch]{};
    for (uint32_t g = 0; g < groups; g += 4) {
      const auto index = size_t(r)*groups + g;
      const auto bits = mat.has_scale_delta ? q4_scale_bits<true>(mat, index)
                                           : q4_scale_bits<false>(mat, index);
      for (uint32_t b = 0; b < Batch; ++b)
        sums[b] = accumulate_q4_groups(sums[b], mat.data + 16*index, q + b*cols + 32*g, bits);
    }
    for (uint32_t b = 0; b < Batch; ++b) out[b*mat.rows+r] = vaddv_f32(sums[b])*xs[b];
  }
}

// Keep one output channel per DOTPROD lane. Each weight quartet is
// transposed once for the whole window, without expanding the 4-bit codes.
struct Q4DotRows {
  alignas(16) int32_t codes[2*kMaxBatchedCols/4];
  alignas(16) float scales[4*(kMaxBatchedCols/32)];

  void pack(const QMatrix& mat, uint32_t row) {
    const uint32_t groups = mat.cols/32;
    const auto* data = mat.data + size_t(row)*groups*16;
    for (uint32_t g = 0; g < groups; ++g) {
      int32x4x4_t words;
      for (unsigned r = 0; r < 4; ++r) {
        const auto w = vld1q_u8(data+16*(g+r*groups));
        words.val[r] = vreinterpretq_s32_u8(veorq_u8(w, vdupq_n_u8(0x88)));
      }
      vst4q_s32(codes+16*g, words);
    }
    for (uint32_t g = 0; g < groups; g += 4) {
      float32x4x4_t block;
      for (unsigned r = 0; r < 4; ++r) {
        const auto offset = size_t(row+r)*groups+g;
        block.val[r] = mat.has_scale_delta ? q4_scales_shifted<true>(mat, offset)
                                           : q4_scales_shifted<false>(mat, offset);
      }
      vst4q_f32(scales+4*g, block);
    }
  }

  template<unsigned Frames, bool Causal>
  __attribute__((target("dotprod"))) void apply(const int8_t* q, const float* xs, uint32_t cols,
                                                uint32_t stride, float* out) const {
    float32x4_t sums[Frames]{};
    BlockSum<true> causal[Frames];
    for (uint32_t g = 0; g < cols/32; ++g) {
      int32x4_t dots[Frames]{};
      for (unsigned half = 0; half < 2; ++half) {
        int8x16_t w[4];
        for (unsigned k = 0; k < 4; ++k) {
          const auto v = vreinterpretq_u8_s32(vld1q_s32(codes+16*g+4*k));
          w[k] = vreinterpretq_s8_u8(half ? vandq_u8(v, vdupq_n_u8(0xf0)) : vshlq_n_u8(v, 4));
        }
        for (unsigned b = 0; b < Frames; ++b) {
          const auto a = vld1q_s8(q+b*cols+32*g+16*half);
          dots[b] = vdotq_laneq_s32(dots[b], w[0], a, 0);
          dots[b] = vdotq_laneq_s32(dots[b], w[1], a, 1);
          dots[b] = vdotq_laneq_s32(dots[b], w[2], a, 2);
          dots[b] = vdotq_laneq_s32(dots[b], w[3], a, 3);
        }
      }
      const auto ws = vld1q_f32(scales+4*g);
      for (unsigned b = 0; b < Frames; ++b) {
        if constexpr (Causal) causal[b].add(g, dots[b], ws);
        else sums[b] = vmlaq_f32(sums[b], vcvtq_f32_s32(dots[b]), ws);
      }
    }
    for (unsigned b = 0; b < Frames; ++b) {
      const auto y = Causal ? causal[b].finish(vdupq_n_f32(xs[b])) : vmulq_n_f32(sums[b], xs[b]);
      vst1q_f32(out+b*stride, y);
    }
  }
};

template<bool Causal = false>
__attribute__((target("dotprod"), noinline)) void project_q4_window(
    const QMatrix& mat, const int8_t* q, const float* xs, uint32_t frames, uint32_t first,
    uint32_t last, float* out) {
  Q4DotRows packed;
  const uint32_t cols = mat.cols, rows = mat.rows;
  for (uint32_t r = first; r < last; r += 4) {
    packed.pack(mat, r);
    uint32_t b = 0;
    for (; b+8 <= frames; b += 8)
      packed.apply<8,Causal>(q+b*cols, xs+b, cols, rows, out+size_t(b)*rows+r);
    if (b+4 <= frames) {
      packed.apply<4,Causal>(q+b*cols, xs+b, cols, rows, out+size_t(b)*rows+r);
      b += 4;
    }
    // The old four-frame kernel scores its tail with the single-row
    // reduction, which rounds differently from extending the last tile.
    for (; b < frames; ++b) {
      for (uint32_t h = r; h < r+4; ++h) {
        const auto* w = mat.data + size_t(h)*(cols/2);
        const auto off = size_t(h)*(cols/32);
#if defined(SYLM_RUNTIME_DOTPROD)
        out[size_t(b)*rows+h] = dot_q4_g32_row_dotprod(w, mat, off, q+b*cols, xs[b], cols);
#else
        out[size_t(b)*rows+h] = dot_q4_g32_row(w, mat, off, q+b*cols, xs[b], nullptr, cols);
#endif
      }
    }
  }
}
#endif

// Share the paired projection across two- and three-hypothesis searches.
// A third hypothesis reuses the same unpacked weights when present.
template<bool Delta, bool Third>
SYLM_I8MM_ATTR void project_q4_beam(const QMatrix& mat, const int8_t* q, const int8_t* packed,
                                     const float* xs, uint32_t first, uint32_t last, float* out) {
  const uint32_t cols = mat.cols, groups = cols/32;
  const auto gains = vcombine_f32(vld1_f32(xs), vld1_f32(xs));
  for (uint32_t r = first; r < last; r += 2) {
    const auto* w0 = mat.data + size_t(r)*cols/2;
    const auto* w1 = w0 + cols/2;
    BlockSum<false> pair;
    // Match dot_q4_g32_row's compile-time accumulation order exactly.
#if defined(__ARM_FEATURE_DOTPROD)
    BlockSum<true> third;
#else
    float32x4_t third = {};
#endif
    for (uint32_t base = 0; base < groups; base += 4) {
      const auto a = q4_scales_shifted<Delta>(mat, size_t(r)*groups + base);
      const auto b = q4_scales_shifted<Delta>(mat, size_t(r+1)*groups + base);
      const auto lo = vzip1q_f32(a, b), hi = vzip2q_f32(a, b);
      const float32x4_t scales[] = {vzip1q_f32(lo, lo), vzip2q_f32(lo, lo),
                                    vzip1q_f32(hi, hi), vzip2q_f32(hi, hi)};
      for (unsigned i = 0; i < 4; ++i) {
        const uint32_t g = base+i;
        const auto p = veorq_u8(vld1q_u8(w0 + g*16), vdupq_n_u8(0x88));
        const auto t = veorq_u8(vld1q_u8(w1 + g*16), vdupq_n_u8(0x88));
        const auto l = vcombine_u8(vget_low_u8(p), vget_low_u8(t));
        const auto h = vcombine_u8(vget_high_u8(p), vget_high_u8(t));
        const int8x16_t rows[] = {
            vreinterpretq_s8_u8(vshlq_n_u8(l, 4)), vreinterpretq_s8_u8(vshlq_n_u8(h, 4)),
            vreinterpretq_s8_u8(vandq_u8(l, vdupq_n_u8(0xf0))),
            vreinterpretq_s8_u8(vandq_u8(h, vdupq_n_u8(0xf0)))};
        int32x4_t dot = {};
        for (unsigned j = 0; j < 4; ++j)
          dot = vmmlaq_s32(dot, rows[j], vld1q_s8(packed + 64*g + 16*j));
        pair.add(i, dot, scales[i]);
        if constexpr (Third) {
          int32x4_t tail = {};
          for (unsigned j = 0; j < 4; ++j) {
            const auto x = vld1_s8(q + 2*cols + 32*g + 8*j);
#if defined(__ARM_FEATURE_DOTPROD)
            tail = vdotq_s32(tail, rows[j], vcombine_s8(x, x));
#else
            tail = vmmlaq_s32(tail, rows[j], vcombine_s8(x, x));
#endif
          }
#if defined(__ARM_FEATURE_DOTPROD)
          tail = vpaddq_s32(tail, tail);
          third.add(i, vzip1q_s32(tail, tail), scales[i]);
#else
          // Like the scalar tail, honor the compiler's FP contraction mode.
          third += vcvtq_f32_s32(tail) * scales[i];
#endif
        }
      }
    }
    const auto two = pair.finish(gains);
    const auto split = vuzp_f32(vget_low_f32(two), vget_high_f32(two));
    vst1_f32(out + r, split.val[0]);
    vst1_f32(out + mat.rows + r, split.val[1]);
    if constexpr (Third) {
#if defined(__ARM_FEATURE_DOTPROD)
      const auto one = third.finish(vdupq_n_f32(xs[2]));
#else
      const auto one = vmulq_n_f32(third, xs[2]);
#endif
      vst1_f32(out + 2*mat.rows + r, vget_low_f32(vuzp1q_f32(one, one)));
    }
  }
}
#endif

}  // namespace

template<uint32_t Dim>
songyan::QuantQuery<Dim>::QuantQuery(const float* src) : values(src) {
  for (uint32_t g = 0; g < Dim/32; ++g)
    scale[g] = quantize_act(src+32*g, q+32*g, 32);
}

template<uint32_t Dim>
void songyan::Q8G32<Dim>::store(const float* src) {
  for (uint32_t g = 0; g < Dim/32; ++g)
    scale[g] = fp32_to_fp16(quantize_act(src+32*g, q+32*g, 32));
}

template<uint32_t Dim>
float songyan::Q8G32<Dim>::dot(const QuantQuery<Dim>& query) const {
  float sum = 0.f;
  for (uint32_t g = 0; g < Dim/32; ++g) {
    const uint32_t i = 32*g;
    sum += dot_q8_row(q+i, fp16_to_fp32(scale[g]), query.q+i, query.scale[g], query.values+i, 32);
  }
  return sum;
}

template<uint32_t Dim>
void songyan::Q8G32<Dim>::accumulate(float* out, float weight) const {
  for (uint32_t g = 0; g < Dim/32; ++g) {
    const float w = weight*fp16_to_fp32(scale[g]);
    for (uint32_t i = 32*g; i < 32*g+32; ++i) out[i] += q[i]*w;
  }
}

template struct songyan::QuantQuery<64>;
template struct songyan::QuantQuery<128>;
template struct songyan::Q8G32<64>;
template struct songyan::Q8G32<128>;

void songyan::SpeechQ4G32::store(const float* src) {
  for (uint32_t g = 0; g < 2; ++g, src += 32) {
    // Point the larger side of the signed range at the largest magnitude.
#if defined(SYLM_SPEECH_ARM64)
    // Find the first extremum as in the signed scalar scan, including ties.
    float32x4_t magnitude = {};
    for (unsigned i = 0; i < 32; i += 4)
      magnitude = vmaxq_f32(magnitude,vabsq_f32(vld1q_f32(src+i)));
    const float largest = vmaxvq_f32(magnitude);
    float peak = 0.f;
    for (unsigned i = 0; i < 32; ++i) {
      if (std::abs(src[i]) != largest) continue;
      peak = src[i];
      break;
    }
    const float inv = peak == 0.f ? 0.f : -8.f/peak;
    float codes[32];
    for (unsigned i = 0; i < 32; i += 4) {
      auto k = vrndiq_f32(vmulq_n_f32(vld1q_f32(src+i),inv));
      k = vmaxq_f32(vdupq_n_f32(-8.f),vminq_f32(vdupq_n_f32(7.f),k));
      vst1q_f32(codes+i,k);
    }
    // Codes and their squared sum are exact. Preserve the low/high order
    // for the non-integral product reduction used for the scale.
    float cross = 0.f, power = 0.f;
    for (uint32_t i = 0; i < 16; ++i) {
      const float lo = codes[i], hi = codes[i+16];
      cross += src[i]*lo;
      cross += src[i+16]*hi;
      power += lo*lo+hi*hi;
      q[16*g+i] = uint8_t((int(lo)+8) | ((int(hi)+8)<<4));
    }
#else
    float peak = 0.f;
    for (unsigned i = 0; i < 32; ++i)
      if (std::abs(src[i]) > std::abs(peak)) peak = src[i];
    const float inv = peak == 0.f ? 0.f : -8.f/peak;
    float cross = 0.f, power = 0.f;
    auto code = [&](unsigned i) {
      const float k = std::clamp(std::nearbyint(src[i]*inv), -8.f, 7.f);
      cross += src[i]*k;
      power += k*k;
      return int(k)+8;
    };
    for (uint32_t i = 0; i < 16; ++i) {
      const int low = code(i);
      const int high = code(i+16);
      q[16*g+i] = uint8_t(low | (high << 4));
    }
#endif
    // Least-squares scale for the actual codes, including clipped values.
    scale[g] = fp32_to_fp16(power ? cross/power : 0.f);
  }
}

float songyan::SpeechQ4G32::dot(const QuantQuery<64>& query) const {
  const QMatrix row{q, {nullptr}, scale, 1, 64, 32, true};
  float sum = 0.f;
  for (uint32_t g = 0; g < 2; ++g)
    sum += dot_q4_g32_row(q+16*g, row, g, query.q+32*g,
                          query.scale[g], query.values+32*g, 32);
  return sum;
}

void songyan::SpeechQ4G32::accumulate(float* out, float weight) const {
  for (uint32_t g = 0; g < 2; ++g, out += 32) {
    const float w = weight*fp16_to_fp32(scale[g]);
    for (uint32_t i = 0; i < 16; ++i) {
      const uint8_t pair = q[16*g+i];
      out[i] += (int(pair & 15)-8)*w;
      out[i+16] += (int(pair >> 4)-8)*w;
    }
  }
}

void songyan::QMatrix::unpack_group32_row(uint32_t index, float* dst) const {
  const size_t base = size_t(index) * (cols / 32);
  for (uint32_t g = 0; g < cols / 32; ++g, dst += 32) {
    const float s = read_scale(*this, base + g);
    const auto* row = data + 16 * (base + g);
    for (uint32_t i = 0; i < 16; ++i) {
      dst[i] = (int(row[i] & 15) - 8) * s;
      dst[16+i] = (int(row[i] >> 4) - 8) * s;
    }
  }
}

void songyan::parallel_chunks(uint32_t count, uint32_t grain, ChunkFn run, void* context) {
  SylmThreadPool::instance().parallel_for_chunks(count, grain, [=](uint32_t first, uint32_t end) {
    run(context, first, end);
  });
}

// The residual is small enough to read in full at beam width two.
// Its two projections share the base matrix's quantized activations.
// Reuse a tile for up to four frames, in the same accumulation order.
template<unsigned Rank, unsigned Frames>
static void add_english_rows(const songyan::QMatrix& m, const songyan::QuantScratch& q,
                            const float* x, float* y, uint32_t first, uint32_t batch) {
  const auto& update = m.english;
  float latent[Frames][Rank];
  for (unsigned j = 0; j < Frames; ++j) {
    const uint32_t frame = first + j;
    const auto* input = q.q.data() + size_t(frame)*m.cols;
    const float scale = batch == 1 ? q.single_scale : q.scales[frame];
#if defined(SYLM_RUNTIME_DOTPROD)
    if (cpu_has_dotprod()) {
      for (unsigned k = 0; k < Rank; k += 2) {
        dot_q8_2rows_dotprod(update.down+k*m.cols, update.scales[k],
                            update.down+(k+1)*m.cols, update.scales[k+1],
                            input, scale, m.cols, &latent[j][k], &latent[j][k+1]);
      }
      continue;
    }
#endif
    for (unsigned k = 0; k < Rank; ++k) {
      latent[j][k] = dot_q8_row(update.down+k*m.cols, update.scales[k], input, scale,
                                x+size_t(frame)*m.cols, m.cols);
    }
  }
  using Tile = songyan::EnglishDelta::Tile<Rank>;
  static_assert(sizeof(Tile) == 16*(sizeof(float)+Rank));
  const auto* tiles = reinterpret_cast<const Tile*>(update.up);
  for (uint32_t row = 0; row < m.rows; row += 16) {
    const auto& tile = tiles[row/16];
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t sums[Frames][4]{};
    for (unsigned k = 0; k < Rank; ++k) {
      const auto block = vld1q_s8(tile.weights[k]);
      const auto lo = vmovl_s8(vget_low_s8(block)), hi = vmovl_s8(vget_high_s8(block));
      const float32x4_t weights[4] = {
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))),
      };
      for (unsigned j = 0; j < Frames; ++j)
        for (unsigned a = 0; a < 4; ++a)
          sums[j][a] = vfmaq_n_f32(sums[j][a], weights[a], latent[j][k]);
    }
    for (unsigned a = 0; a < 4; ++a) {
      const auto scale = vld1q_f32(tile.scales+a*4);
      for (unsigned j = 0; j < Frames; ++j) {
        auto* dst = y+size_t(first+j)*m.rows+row+a*4;
        vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), sums[j][a], scale));
      }
    }
#else
    for (unsigned j = 0; j < Frames; ++j) {
      auto* dst = y+size_t(first+j)*m.rows+row;
      for (unsigned a = 0; a < 16; ++a) {
        float sum = 0;
        for (unsigned k = 0; k < Rank; ++k) sum += latent[j][k]*tile.weights[k][a];
        dst[a] += sum*tile.scales[a];
      }
    }
#endif
  }
}

template<unsigned Rank>
static void add_english(const songyan::QMatrix& m, const songyan::QuantScratch& q,
                        const float* x, float* y, uint32_t batch) {
  uint32_t first = 0;
  for (; first + 4 <= batch; first += 4) add_english_rows<Rank, 4>(m, q, x, y, first, batch);
  if (first + 2 <= batch) {
    add_english_rows<Rank, 2>(m, q, x, y, first, batch);
    first += 2;
  }
  if (first < batch) add_english_rows<Rank, 1>(m, q, x, y, first, batch);
}

void songyan::QuantScratch::multiply(const QMatrix& m, const float* x, float* y, uint32_t batch) {
  project(m, x, y, batch);
  // The projection has several fast paths, including I8MM audio tiles.
  // All of them leave the same row-wise activations available here.
  if (!m.english.down) return;
  if (m.english.rank == 8) add_english<8>(m, *this, x, y, batch);
  else add_english<16>(m, *this, x, y, batch);
}

void songyan::QuantScratch::project(const QMatrix& m, const float* x, float* y, uint32_t batch) {
  size_t count = static_cast<size_t>(batch) * m.cols;
  if (q.size() < count) q.resize(count);
  if (batch == 1) {
    single_scale = matvec_q(m, x, q.data(), y);
    return;
  }
  if (pack.size() < count) pack.resize(count);
  if (scales.size() < batch) scales.resize(batch);
#if defined(SYLM_SPEECH_ARM64)
  // The acoustic tiles have 24 or 96 frames. Keep a six-frame panel
  // together, using the existing activation scratch.
  if (batch >= 6 && !(batch % 6) && m.is_int4 && m.scales_f16 &&
      !(m.rows % 4) && !(m.cols % 128) && m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    quantize_batch(x, batch, m.cols, q.data(), scales.data());
    for (uint32_t j = 0; j < batch; j += 6) {
      auto* dst = pack.data()+size_t(j)*m.cols;
      for (uint32_t g = 0; g < m.cols/16; ++g) {
        for (unsigned p = 0; p < 3; ++p) {
          const auto* a = q.data()+size_t(j+2*p)*m.cols+16*g;
          const auto left = vreinterpretq_s64_s8(vld1q_s8(a));
          const auto right = vreinterpretq_s64_s8(vld1q_s8(a+m.cols));
          vst1q_s8(dst+16*(6*g+p),vreinterpretq_s8_s64(vzip1q_s64(left,right)));
          vst1q_s8(dst+16*(6*g+p+3),vreinterpretq_s8_s64(vzip2q_s64(left,right)));
        }
      }
    }
    parallel_chunks(m.rows/4, 16, [&](uint32_t first, uint32_t last) {
      Q4RowPair packed[2];
      for (uint32_t i = 4*first; i < 4*last; i += 4) {
        packed[0].unpack<true>(m, i);
        packed[1].unpack<true>(m, i+2);
        for (uint32_t j = 0; j < batch; j += 6)
          project_q4_tile<false, 2, 3>(packed, pack.data()+size_t(j)*m.cols,
                                       scales.data()+j, m.cols, m.rows, y+size_t(j)*m.rows+i);
      }
    });
    return;
  }
#endif
  quantize_batch(x, batch, m.cols, q.data(), scales.data(), pack.data());
#if defined(SYLM_SPEECH_ARM64)
  if ((batch == 2 || batch == 3) && m.is_int4 && m.scales_f16 && !(m.cols % 128) &&
      m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    const auto project = batch == 2
        ? (m.has_scale_delta ? project_q4_beam<true, false> : project_q4_beam<false, false>)
        : (m.has_scale_delta ? project_q4_beam<true, true> : project_q4_beam<false, true>);
    parallel_chunks(m.rows/2, 32, [&](uint32_t first, uint32_t end) {
      project(m, q.data(), pack.data(), scales.data(), 2*first, 2*end, y);
    });
    // The output table has an odd number of entries. Use the ordinary single
    // row reduction for just the last one.
    if (m.rows & 1u)
      matmul_q4_i8mm_range<false>(m, x, q.data(), pack.data(), scales.data(), batch,
                                  m.rows-1, m.rows, y);
    return;
  }
#endif
#if defined(SYLM_SPEECH_ARM64) && (defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD))
  const bool can_i8mm =
      batch >= 2 && m.cols <= kMaxBatchedCols && (m.cols % 8) == 0 && cpu_has_i8mm();
  if (!can_i8mm && m.is_int4 && m.scales_f16 && !(m.cols % 128)) {
#if defined(SYLM_RUNTIME_DOTPROD)
    const bool use_dp = cpu_has_dotprod();
#else
    constexpr bool use_dp = true;
#endif
    const uint64_t work = static_cast<uint64_t>(batch) * m.rows * m.cols;
    const auto run_speech_q4 = [&](auto&& range_fn) {
      if (work >= 1000000ULL && m.rows >= 128) {
        const uint32_t max_t = (work >= 2000000ULL) ? 4u : 2u;
        SylmThreadPool::instance().parallel_for_chunks(m.rows, 48, max_t, range_fn);
      } else {
        range_fn(0, m.rows);
      }
    };
    if (use_dp && (batch == 2 || batch == 3)) {
      const auto project_fn = batch == 2 ? project_q4_small_batch<2> : project_q4_small_batch<3>;
      run_speech_q4([&](uint32_t r_begin, uint32_t r_end) {
        project_fn(m, q.data(), scales.data(), r_begin, r_end, y);
      });
      return;
    }
    if (use_dp && batch >= 4 && m.cols <= kMaxBatchedCols) {
      run_speech_q4([&](uint32_t r_begin, uint32_t r_end) {
        // A three-way split of 1280 output rows leaves a partial quartet
        // on every worker. Only those trailing rows need the one-row path.
        const auto end = r_end - (r_end - r_begin) % 4;
        project_q4_window(m, q.data(), scales.data(), batch, r_begin, end, y);
        if (end < r_end) {
          matmul_q4_dotprod_fallback_range(m, x, q.data(), scales.data(), batch, end, r_end, y);
        }
      });
      return;
    }
  }
#endif
  matmul_q_batch_prequant(m, x, q.data(), scales.data(), batch, y, pack.data());
}

void songyan::Rank8Delta::add(const QuantScratch& scratch, const QMatrix& base, const float* x,
                              float* y, uint32_t batch, uint32_t first) const {
  // Consume the base projection's quantized input before another projection
  // reuses its scratch space. The intermediate eight values stay in float.
  for (uint32_t b = 0; b < batch; ++b) {
    const size_t start = size_t(b)*base.cols;
    const float scale = batch == 1 ? scratch.single_scale : scratch.scales[b];
    float mid[8];
    for (uint32_t i = 0; i < 8; ++i) {
      mid[i] = dot_q8_row(down + i*base.cols, fp16_to_fp32(down_scales[i]),
                          scratch.q.data()+start, scale, x+start, base.cols);
    }
    for (uint32_t j = 0; j < base.rows; ++j) {
      const int8_t* row = up + 8*(first+j);
      float sum = 0.f;
      for (uint32_t i = 0; i < 8; ++i) sum += mid[i]*row[i];
      *y++ += sum*fp16_to_fp32(up_scales[first+j]);
    }
  }
}

void songyan::QuantScratch::prefill(const QMatrix& m, const float* x, float* y, uint32_t batch) {
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
  if (batch > 1 && m.cols <= kMaxBatchedCols && !(m.cols % 8) && cpu_has_i8mm()) {
    const size_t count = size_t(batch)*m.cols;
    q.resize(count);
    pack.resize(count);
    scales.resize(batch);
    quantize_batch(x, batch, m.cols, q.data(), scales.data(), pack.data());
    if (m.is_int4) matmul_q4_i8mm<true>(m, x, q.data(), pack.data(), scales.data(), batch, y);
    else matmul_q8_i8mm<true>(m, x, q.data(), pack.data(), scales.data(), batch, y);
    return;
  }
#endif
  uint32_t b = 0;
#if defined(SYLM_SPEECH_ARM64) && (defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD))
  // The dictation prompt and audio tiles must round like individually
  // generated tokens. Leave the last one to three frames to that same path.
  bool eligible = batch >= 4 && m.cols <= kMaxBatchedCols && !(m.rows%4) &&
                  (m.is_int4 ? m.scales_f16 && !(m.cols%128) : !(m.cols%16));
#if defined(SYLM_RUNTIME_DOTPROD)
  eligible = eligible && cpu_has_dotprod();
#endif
  if (eligible) {
    b = batch - batch%4;
    const auto count = size_t(b)*m.cols;
    if (q.size() < count) q.resize(count);
    if (scales.size() < b) scales.resize(b);
    quantize_batch(x, b, m.cols, q.data(), scales.data());
    parallel_chunks(m.rows/4, 12, [&](uint32_t first, uint32_t last) {
      if (m.is_int4)
        project_q4_window<true>(m, q.data(), scales.data(), b, 4*first, 4*last, y);
      else
        project_q8_prefill(m, q.data(), scales.data(), b, 4*first, 4*last, y);
    });
  }
#endif
  for (; b < batch; ++b) multiply(m, x + b*m.cols, y + b*m.rows);
}
