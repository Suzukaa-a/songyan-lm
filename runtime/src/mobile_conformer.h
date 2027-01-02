#pragma once

#include "mobile_features.h"

namespace songyan::mobile::conformer {
using features::Linear;
constexpr uint32_t C = 256, TILE = 16;

inline float silu(float x) { return x / (1.f + std::exp(-x)); }

inline void fmadd(float* dst, const float* src, const float* w, uint32_t n) {
#if defined(__ARM_NEON)
  uint32_t k = 0;
  for (; k + 8 <= n; k += 8) {
#if defined(__aarch64__)
    vst1q_f32(dst + k, vfmaq_f32(vld1q_f32(dst + k), vld1q_f32(src + k), vld1q_f32(w + k)));
    vst1q_f32(dst + k + 4, vfmaq_f32(vld1q_f32(dst + k + 4), vld1q_f32(src + k + 4), vld1q_f32(w + k + 4)));
#else
    vst1q_f32(dst + k, vmlaq_f32(vld1q_f32(dst + k), vld1q_f32(src + k), vld1q_f32(w + k)));
    vst1q_f32(dst + k + 4, vmlaq_f32(vld1q_f32(dst + k + 4), vld1q_f32(src + k + 4), vld1q_f32(w + k + 4)));
#endif
  }
  for (; k + 4 <= n; k += 4) {
#if defined(__aarch64__)
    vst1q_f32(dst + k, vfmaq_f32(vld1q_f32(dst + k), vld1q_f32(src + k), vld1q_f32(w + k)));
#else
    vst1q_f32(dst + k, vmlaq_f32(vld1q_f32(dst + k), vld1q_f32(src + k), vld1q_f32(w + k)));
#endif
  }
  for (; k < n; ++k) dst[k] += src[k] * w[k];
#elif defined(__AVX2__)
  uint32_t k = 0;
  for (; k + 16 <= n; k += 16) {
#if defined(__FMA__) || defined(_MSC_VER)
    _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(w + k), _mm256_loadu_ps(dst + k)));
    _mm256_storeu_ps(dst + k + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + k + 8), _mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(dst + k + 8)));
#else
    _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_mul_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(w + k))));
    _mm256_storeu_ps(dst + k + 8, _mm256_add_ps(_mm256_loadu_ps(dst + k + 8), _mm256_mul_ps(_mm256_loadu_ps(src + k + 8), _mm256_loadu_ps(w + k + 8))));
#endif
  }
  for (; k + 8 <= n; k += 8) {
#if defined(__FMA__) || defined(_MSC_VER)
    _mm256_storeu_ps(dst + k, _mm256_fmadd_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(w + k), _mm256_loadu_ps(dst + k)));
#else
    _mm256_storeu_ps(dst + k, _mm256_add_ps(_mm256_loadu_ps(dst + k), _mm256_mul_ps(_mm256_loadu_ps(src + k), _mm256_loadu_ps(w + k))));
#endif
  }
  for (; k < n; ++k) dst[k] += src[k] * w[k];
#else
  for (uint32_t k = 0; k < n; ++k) dst[k] += src[k] * w[k];
#endif
}

struct Decoder {
  virtual ~Decoder() = default;
  virtual SpeechResult recognize(const float* pcm, uint32_t samples, const SpeechReader& read) const = 0;
};

std::unique_ptr<Decoder> read_transcription(Reader& r, const Header& h);

struct Kernel {
  const float *weights, *bias;

  void read(Reader& r, uint32_t channels) {
    weights = r.take<float>(9*channels);
    bias = r.take<float>(channels);
  }
};

struct Reduction {
  Kernel kernel;
  Linear project;
  void read(Reader& r) {
    kernel.read(r, C);
    project.read(r, C, C);
  }
};

template<uint32_t MEL, uint32_t D, bool smooth>
struct Frontend {
  static constexpr uint32_t FFT = 512, BINS = 257;
  static constexpr uint32_t WIDTH = MEL/8;
  static float activate(float x) { return smooth ? silu(x) : std::max(0.f, x); }

  const float* filters;
  Kernel start;
  Reduction first, second;
  Linear projection;

  void read(Reader& r) {
    filters = r.take<float>(MEL*BINS);
    start.read(r, C);
    first.read(r);
    second.read(r);
    projection.read(r, D, WIDTH*C);
  }

  Floats mel(const float* pcm, uint32_t samples) const {
    static const features::Spectrum spec(true);
    const uint32_t n = samples/160;
    Floats out(n*MEL);
    parallel_chunks(n, 32, [&](uint32_t begin, uint32_t end) {
      for (uint32_t t = begin; t < end; ++t) {
        float fft[FFT]{}, power[BINS];
        for (uint32_t j = 0; j < 400; ++j) {
          const int index = int(160*t+j)-200;
          if (index < 0 || index >= int(samples)) continue;
          const float x = pcm[index] - (index ? .97f*pcm[index-1] : 0.f);
          fft[spec.reverse[j+56]] = x*spec.window[j];
        }
        spec.transform(fft, power, BINS);
        for (uint32_t b = 0; b < MEL; ++b)
          out[t*MEL+b] = std::log(dot(power, filters+b*BINS, BINS)+0x1p-24f);
      }
    });
    parallel_chunks(MEL, 16, [&](uint32_t begin, uint32_t end) {
      for (uint32_t b = begin; b < end; ++b) {
        double mean = 0, sum = 0;
        for (uint32_t t = 0; t < n; ++t) mean += out[t*MEL+b];
        mean /= n;
        for (uint32_t t = 0; t < n; ++t) {
          const double d = out[t*MEL+b]-mean;
          sum += d*d;
        }
        const float scale = float(1./(std::sqrt(sum/(n-1))+1.e-5));
        for (uint32_t t = 0; t < n; ++t) out[t*MEL+b] = (out[t*MEL+b]-float(mean))*scale;
      }
    });
    return out;
  }

  static void first_row(std::span<const float> input, uint32_t t, const Kernel& kernel, float* out) {
    for (uint32_t x = 0; x < WIDTH*4; ++x) {
      float* row = out+x*C;
      std::copy_n(kernel.bias, C, row);
      for (uint32_t i = 0; i < 3; ++i) {
        if (2*t+i == 0 || 2*t+i-1 >= input.size()/MEL) continue;
        const float* src = input.data()+(2*t+i-1)*MEL;
        for (uint32_t j = 0; j < 3; ++j) {
          if (2*x+j == 0 || 2*x+j-1 >= MEL) continue;
          add(row, kernel.weights+(3*i+j)*C, src[2*x+j-1], C);
        }
      }
      for (uint32_t k = 0; k < C; ++k) row[k] = activate(row[k]);
    }
  }

  template<class Row>
  static void reduce(const Reduction& stage, uint32_t columns, uint32_t rows, uint32_t t,
                     Row source, float* tmp, float* output, QuantScratch& q) {
    for (uint32_t x = 0; x < columns; ++x) std::copy_n(stage.kernel.bias, C, tmp+x*C);
    for (uint32_t i = 0; i < 3; ++i) {
      if (2*t+i == 0 || 2*t+i-1 >= rows) continue;
      const float* line = source(2*t+i-1);
      for (uint32_t x = 0; x < columns; ++x) {
        for (uint32_t j = 0; j < 3; ++j) {
          if (2*x+j == 0 || 2*x+j-1 >= columns*2) continue;
          const float* src = line+(2*x+j-1)*C;
          const float* w = stage.kernel.weights+(3*i+j)*C;
          fmadd(tmp+x*C, src, w, C);
        }
      }
    }
    stage.project.apply(q, tmp, output, columns);
    for (uint32_t k = 0; k < columns*C; ++k) output[k] = activate(output[k]);
  }

  Floats encode(const float* pcm, uint32_t samples, QuantScratch& q, bool scale_input) const {
    const auto input = mel(pcm, samples);
    const uint32_t n1 = (samples/160+1)/2, n2 = (n1+1)/2, n3 = (n2+1)/2;
    Floats encoded(n3*D);
    const uint32_t tiles = (n3 + TILE - 1) / TILE;
    const float input_scale = std::sqrt(float(D));
    // Streaming the three convolution rows per worker avoids materializing the
    // full 256-channel activation for a single 35 second recording.
    parallel_chunks(tiles, 1, [&](uint32_t tile_begin, uint32_t tile_end) {
      const uint32_t begin = tile_begin * TILE;
      const uint32_t end = std::min(tile_end * TILE, n3);
      if (begin >= end) return;
      Floats a(3*4*WIDTH*C), b(3*2*WIDTH*C), temp1(2*WIDTH*C), temp2(WIDTH*C), row(WIDTH*C), flat(TILE*WIDTH*C);
      QuantScratch local_q;
      QuantScratch& scratch = (tiles < 2) ? q : local_q;
      uint32_t b_pos = begin ? 2*begin - 1 : 0;
      uint32_t a_pos = b_pos ? 2*b_pos - 1 : 0;
      auto row1 = [&](uint32_t t) {
        auto* dest = a.data()+(t%3)*4*WIDTH*C;
        if (t >= a_pos) {
          first_row(input, t, start, dest);
          a_pos = t+1;
        }
        return dest;
      };
      auto row2 = [&](uint32_t t) {
        auto* dest = b.data()+(t%3)*2*WIDTH*C;
        if (t >= b_pos) {
          reduce(first, 2*WIDTH, n1, t, row1, temp1.data(), dest, scratch);
          b_pos = t+1;
        }
        return dest;
      };
      for (uint32_t t = begin; t < end; t += TILE) {
        const auto count = std::min(TILE, end-t);
        for (uint32_t i = 0; i < count; ++i) {
          reduce(second, WIDTH, n2, t+i, row2, temp2.data(), row.data(), scratch);
          for (uint32_t k = 0; k < C; ++k)
            for (uint32_t x = 0; x < WIDTH; ++x) flat[(i*C+k)*WIDTH+x] = row[x*C+k];
        }
        float* dst = encoded.data()+t*D;
        projection.apply(scratch, flat.data(), dst, count);
        if (scale_input) {
          for (uint32_t i = 0; i < count*D; ++i) dst[i] *= input_scale;
        }
      }
    });
    return encoded;
  }
};

template<uint32_t D, class Norm>
struct Convolution {
  Norm norm;
  Linear input, output;
  Kernel kernel;
  void read(Reader& r) {
    norm.read(r, D);
    input.read(r, 2*D, D);
    kernel.read(r, D);
    output.read(r, D, D);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* gated, float* tmp, float* expanded) const {
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      norm.apply(x+t*D, tmp, m);
      input.apply(q, tmp, expanded, m);
      for (uint32_t i = 0; i < m; ++i) {
        const auto* src = expanded+2*i*D;
        for (uint32_t j = 0; j < D; ++j)
          gated[(t+i)*D+j] = src[j]/(1.f+std::exp(-src[D+j]));
      }
    }
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      for (uint32_t i = 0; i < m; ++i) {
        auto* row = tmp+i*D;
        std::copy_n(kernel.bias, D, row);
        for (uint32_t k = 0; k < 9; ++k) {
          if (t+i+k < 4 || t+i+k-4 >= n) continue;
          const auto* src = gated+(t+i+k-4)*D;
          const auto* w = kernel.weights+k*D;
          for (uint32_t j = 0; j < D; ++j) row[j] += w[j]*src[j];
        }
        for (uint32_t j = 0; j < D; ++j) row[j] = silu(row[j]);
      }
      output.apply(q, tmp, expanded, m);
      add(x+t*D, expanded, 1.f, m*D);
    }
  }
};

}  // namespace songyan::mobile::conformer
