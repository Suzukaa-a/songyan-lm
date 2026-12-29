#pragma once

#include "speech_internal.h"
#include <numbers>

namespace songyan::mobile::features {

struct Normalization {
  uint32_t dim;
  const float *gain, *bias;
  void read(Reader& r, uint32_t size) {
    dim = size;
    gain = r.take<float>(size);
    bias = r.take<float>(size);
  }
  struct Stats { float mean, scale; };

  Stats stats(const float* src) const {
    float mean = 0, energy = 0;
    for (uint32_t i = 0; i < dim; ++i) mean += src[i];
    mean /= dim;
    for (uint32_t i = 0; i < dim; ++i) energy += (src[i]-mean)*(src[i]-mean);
    return {mean, 1.f/std::sqrt(energy/dim+1.e-5f)};
  }

  void apply(const float* src, float* dst, uint32_t n = 1, const Stats* cached = nullptr) const {
    parallel_chunks(n, cached ? 24 : 6, [&](uint32_t begin, uint32_t end) {
      for (uint32_t t = begin; t < end; ++t) {
        const auto* row = src+t*dim;
        auto* out = dst+t*dim;
        const auto [mean, scale] = cached ? cached[t] : stats(row);
        for (uint32_t i = 0; i < dim; ++i) out[i] = (row[i]-mean)*scale*gain[i]+bias[i];
      }
    });
  }
};

// The two language decisions use different learned weights with the same
// channel-wise filter. Neither prompt slots nor padding belong in the filter.
struct GateFrames {
  static constexpr uint32_t R = 128, D = 512;
  Normalization norm;
  const float *down, *bias, *context, *shift;

  static float activate(float x) { return x/(1.f+std::exp(-x)); }

  void read(Reader& r) {
    norm.read(r, D);
    down = r.take<float>(R*D);
    bias = r.take<float>(R);
    context = r.take<float>(5*R);
    shift = r.take<float>(R);
  }

  void project(const float* x, uint32_t size, float* query, float* frames) const {
    float z[D];
    for (uint32_t t = 0; t <= size; ++t) {
      norm.apply(x+(t ? t+3 : 0)*D, z);
      auto* dst = t ? frames+(t-1)*R : query;
      for (uint32_t j = 0; j < R; ++j)
        dst[j] = activate(dot(z, down+j*D, D)+bias[j]);
    }
  }

  void local(const float* frames, uint32_t size, uint32_t t, float* row) const {
    std::copy_n(shift, R, row);
    add(row, frames+t*R, 1.f, R);
    for (uint32_t k = 0; k < 5; ++k) {
      if (t+k < 2 || t+k-2 >= size) continue;
      const auto* src = frames+(t+k-2)*R;
      for (uint32_t j = 0; j < R; ++j) row[j] += src[j]*context[k*R+j];
    }
  }
};

struct Linear {
  QMatrix w;
  const float* bias;
  void read(Reader& r, uint32_t rows, uint32_t cols) {
    w = r.matrix(rows, cols);
    bias = r.take<float>(rows);
  }
  void apply(QuantScratch& scratch, const float* src, float* dst, uint32_t n) const {
    scratch.multiply(w, src, dst, n);
    for (uint32_t i = 0; i < n; ++i) add(dst+i*w.rows, bias, 1.f, w.rows);
  }
};

struct Spectrum {
  static constexpr uint32_t WIN = 400, FFT = 512, BANDS = 80;
  float window[WIN], cosine[FFT/2], sine[FFT/2];
  uint32_t reverse[FFT];
  explicit Spectrum(bool hann = false) {
    const double tau = 2*std::numbers::pi;
    for (uint32_t k = 0; k < WIN; ++k)
      window[k] = float(hann ? .5-.5*std::cos(tau*k/(WIN-1)) : .54-.46*std::cos(tau*k/(WIN-1)));
    for (uint32_t k = 0; k < FFT/2; ++k) {
      cosine[k] = float(std::cos(tau*k/FFT));
      sine[k] = float(-std::sin(tau*k/FFT));
    }
    for (uint32_t i = 0; i < FFT; ++i) {
      uint32_t j = 0;
      for (uint32_t k = 1; k < FFT; k <<= 1) j = 2*j + ((i & k) != 0);
      reverse[i] = j;
    }
  }
  void mel(const float* pcm, const float* filters, float* output) const {
    float re[FFT]{}, power[FFT/2];
    float mean = 0;
    for (uint32_t j = 0; j < WIN; ++j) mean += pcm[j];
    mean /= WIN;
    float last = pcm[0] - mean;
    for (uint32_t j = 0; j < WIN; ++j) {
      float sample = pcm[j]-mean;
      re[reverse[j]] = (sample-.97f*last)*32768.f*window[j];
      last = sample;
    }
    transform(re, power, FFT/2);
    for (uint32_t b = 0; b < BANDS; ++b)
      output[b] = std::log(std::max(dot(power, filters+b*(FFT/2), FFT/2), 1.1920929e-7f));
  }

  void transform(float* re, float* power, uint32_t bins) const {
    float im[FFT]{};
    for (uint32_t len = 2; len <= FFT; len <<= 1) {
      for (uint32_t base = 0; base < FFT; base += len) {
        for (uint32_t j = 0; j < len/2; ++j) {
          const uint32_t a = base+j, b = a+len/2, k = j*(FFT/len);
          const float x = cosine[k]*re[b]-sine[k]*im[b];
          const float y = sine[k]*re[b]+cosine[k]*im[b];
          re[b] = re[a]-x;
          im[b] = im[a]-y;
          re[a] += x;
          im[a] += y;
        }
      }
    }
    for (uint32_t j = 0; j < bins; ++j) power[j] = re[j]*re[j]+im[j]*im[j];
  }
};

}  // namespace songyan::mobile::features
