#include "speech_internal.h"

#include <numbers>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif

namespace songyan::mobile {
namespace {

constexpr uint32_t D = 896, FF = 3584, C = 480;
constexpr uint32_t BINS = 201, MEL = 128, FFT = 400;
constexpr uint32_t CHUNK = 100, TOKENS = 13, WINDOW = 8 * TOKENS;

struct Affine {
  QMatrix w;
  const float* b;
  void read(Reader& r, uint32_t rows, uint32_t cols) {
    w = r.matrix(rows, cols);
    b = r.take<float>(rows);
  }
  void run(QuantScratch& scratch, const float* x, float* y, uint32_t n) const {
    scratch.multiply(w, x, y, n);
    for (uint32_t t = 0; t < n; ++t) add(y + t*w.rows, b, 1.f, w.rows);
  }
};

struct LayerNorm {
  const float *w, *b;
  void read(Reader& r) {
    w = r.take<float>(D);
    b = r.take<float>(D);
  }
  void run(const float* x, float* y, uint32_t n) const {
    for (uint32_t t = 0; t < n; ++t, x += D, y += D) {
      float mean = 0;
      for (uint32_t j = 0; j < D; ++j) mean += x[j];
      mean /= D;
      float var = 0;
      for (uint32_t j = 0; j < D; ++j) var += (x[j]-mean)*(x[j]-mean);
      const float inv = 1.f/std::sqrt(var/D + 1.e-5f);
      for (uint32_t j = 0; j < D; ++j) y[j] = (x[j]-mean)*inv*w[j]+b[j];
    }
  }
};

struct EncoderLayer {
  LayerNorm ln1, ln2;
  Affine q, k, v, o, ff1, ff2;
  void read(Reader& r) {
    ln1.read(r);
    for (auto* m : {&q, &k, &v, &o}) m->read(r, D, D);
    ln2.read(r);
    ff1.read(r, FF, D);
    ff2.read(r, D, FF);
  }
};

struct Attention {
  const float *norm_w, *qn, *kn, *gate;
  QMatrix q, kv, out;
  Floats memory;
  void read(Reader& r, uint32_t d) {
    norm_w = r.take<float>(d);
    qn = r.take<float>(HD);
    kn = r.take<float>(HD);
    gate = r.take<float>(d);
    q = r.matrix(d, d, true);
    kv = r.matrix(2*d, d, true);
    out = r.matrix(d, d, true);
  }
};

inline float gelu(float x) {
  return .5f*x*(1.f+std::erf(.7071067811865475f*x));
}

#if defined(__ARM_NEON) || defined(__AVX2__)
constexpr float kInvSqrt2 = 0.7071067811865475f;
constexpr float kErfClamp = 4.5f;
constexpr float kA1 = 0.0705230784f;
constexpr float kA2 = 0.0422820123f;
constexpr float kA3 = 0.0092705272f;
constexpr float kA4 = 0.0001520143f;
constexpr float kA5 = 0.0002765672f;
constexpr float kA6 = 0.0000430638f;
#endif

#if defined(__ARM_NEON)
inline float32x4_t fma_neon(float32x4_t a, float32x4_t b, float32x4_t c) {
#if defined(__ARM_FEATURE_FMA) || defined(__aarch64__)
  return vfmaq_f32(c, a, b);
#else
  return vmlaq_f32(c, a, b);
#endif
}

inline float32x4_t gelu_neon(float32x4_t x) {
  const float32x4_t half = vdupq_n_f32(0.5f);
  const float32x4_t one = vdupq_n_f32(1.0f);
  const float32x4_t z = vmulq_f32(x, vdupq_n_f32(kInvSqrt2));
  const float32x4_t az = vminq_f32(vabsq_f32(z), vdupq_n_f32(kErfClamp));
  float32x4_t p = fma_neon(az, vdupq_n_f32(kA6), vdupq_n_f32(kA5));
  p = fma_neon(az, p, vdupq_n_f32(kA4));
  p = fma_neon(az, p, vdupq_n_f32(kA3));
  p = fma_neon(az, p, vdupq_n_f32(kA2));
  p = fma_neon(az, p, vdupq_n_f32(kA1));
  p = fma_neon(az, p, one);
  p = vmulq_f32(p, p);
  p = vmulq_f32(p, p);
  p = vmulq_f32(p, p);
  p = vmulq_f32(p, p);
#if defined(__aarch64__)
  const float32x4_t inv = vdivq_f32(one, p);
#else
  float32x4_t inv = vrecpeq_f32(p);
  inv = vmulq_f32(vrecpsq_f32(p, inv), inv);
  inv = vmulq_f32(vrecpsq_f32(p, inv), inv);
#endif
  const float32x4_t e = vsubq_f32(one, inv);
  const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(z), vdupq_n_u32(0x80000000u));
  const float32x4_t erf_v = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(e), sign));
  return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, erf_v));
}
#elif defined(__AVX2__)
inline __m256 fma_avx2(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__) || defined(_MSC_VER)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline __m256 gelu_avx2(__m256 x) {
  const __m256 half = _mm256_set1_ps(0.5f);
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 z = _mm256_mul_ps(x, _mm256_set1_ps(kInvSqrt2));
  const __m256 az = _mm256_min_ps(_mm256_andnot_ps(sign_mask, z), _mm256_set1_ps(kErfClamp));
  __m256 p = fma_avx2(az, _mm256_set1_ps(kA6), _mm256_set1_ps(kA5));
  p = fma_avx2(az, p, _mm256_set1_ps(kA4));
  p = fma_avx2(az, p, _mm256_set1_ps(kA3));
  p = fma_avx2(az, p, _mm256_set1_ps(kA2));
  p = fma_avx2(az, p, _mm256_set1_ps(kA1));
  p = fma_avx2(az, p, one);
  p = _mm256_mul_ps(p, p);
  p = _mm256_mul_ps(p, p);
  p = _mm256_mul_ps(p, p);
  p = _mm256_mul_ps(p, p);
  const __m256 e = _mm256_sub_ps(one, _mm256_div_ps(one, p));
  const __m256 erf_v = _mm256_or_ps(e, _mm256_and_ps(z, sign_mask));
  return _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf_v));
}
#endif

void gelu_vec(float* dst, const float* bias, uint32_t n) {
  uint32_t j = 0;
#if defined(__ARM_NEON)
  if (bias) {
    for (; j + 4 <= n; j += 4) {
      const float32x4_t x = vaddq_f32(vld1q_f32(dst + j), vld1q_f32(bias + j));
      vst1q_f32(dst + j, gelu_neon(x));
    }
  } else {
    for (; j + 4 <= n; j += 4)
      vst1q_f32(dst + j, gelu_neon(vld1q_f32(dst + j)));
  }
#elif defined(__AVX2__)
  if (bias) {
    for (; j + 8 <= n; j += 8) {
      const __m256 x = _mm256_add_ps(_mm256_loadu_ps(dst + j), _mm256_loadu_ps(bias + j));
      _mm256_storeu_ps(dst + j, gelu_avx2(x));
    }
  } else {
    for (; j + 8 <= n; j += 8)
      _mm256_storeu_ps(dst + j, gelu_avx2(_mm256_loadu_ps(dst + j)));
  }
#endif
  if (bias) {
    for (; j < n; ++j) dst[j] = gelu(dst[j] + bias[j]);
  } else {
    for (; j < n; ++j) dst[j] = gelu(dst[j]);
  }
}

struct SubsampleScratch {
  static constexpr uint32_t batch = 32;
  Floats a, b, columns;
  void ensure() {
    if (a.size() < 64*50*C) a.resize(64*50*C);
    if (b.size() < 32*25*C) b.resize(32*25*C);
    if (columns.size() < batch*C*9) columns.resize(batch*C*9);
  }
  void reset() {
    Floats().swap(a);
    Floats().swap(b);
    Floats().swap(columns);
  }
};

// One window stays resident. The encoder's attention mask has no cross-window edges.
void mix_heads(const float* q, const float* k, const float* v, uint32_t n, uint32_t stride,
               float* y, float* p, uint32_t d) {
  for (uint32_t a = 0; a < d; a += HD) {
    for (uint32_t j = 0; j < n; ++j)
      p[j] = dot(q+a, k+j*stride+a, HD) * .125f;
    softmax(p, n);
    std::fill_n(y+a, HD, 0.f);
    for (uint32_t j = 0; j < n; ++j) add(y+a, v+j*stride+a, p[j], HD);
  }
}

struct Audio final : Acoustic {
  Mapped file;
  Header h{};
  const float *bank, *hann, *conv1, *b1, *b2, *b3;
  QMatrix conv2, conv3, subsample;
  std::vector<EncoderLayer> layers;
  LayerNorm post;
  const float *weights, *outnorm;
  std::array<const float*, 4> tap_norm;
  QMatrix proj_in, proj_out, expert_in, expert_out;
  const float* language = nullptr;
  uint32_t expert_width = 0;
  Affine first, second;
  Floats tokens;
  std::vector<Attention> readers;
  uint32_t frames = 0;
  QuantScratch scratch;
  Floats x, q, y, p;

  int load(const Header& keyboard, const char* path) {
    int status = file.open_file(path);
    if (status) return status;
    std::memcpy(&h, file.data, sizeof(h));
    if (h.version == 4) {
      // Audio v4 uses the response-adapter field for three equal-width projections.
      expert_width = h.response;
      if (keyboard.aligned() || !expert_width || expert_width > D/3 || expert_width % 32) return SYM_FORMAT;
    } else if (h.version != keyboard.version) {
      return SYM_FORMAT;
    }
    if (std::memcmp(h.magic, "SYNA", 4) || h.bytes != file.size ||
        std::memcmp(keyboard.pair, h.pair, 16) || h.d != keyboard.d || h.layers != keyboard.layers ||
        h.stride != keyboard.stride || h.eps != keyboard.eps || h.language_layers != keyboard.language_layers ||
        h.enc_layers != keyboard.enc_layers || h.enc_dim != D || h.enc_layers < 4 || h.enc_layers > 18 ||
        h.taps[3] != h.enc_layers-1) return SYM_FORMAT;
    if (!h.bits && (!h.aligned() || std::memcmp(keyboard.magic, "SYDR", 4))) return SYM_FORMAT;
    if (!h.aligned()) {
      if (h.stride != 3) return SYM_FORMAT;
      for (int i = 1; i < 4; ++i) if (h.taps[i] <= h.taps[i-1]) return SYM_FORMAT;
    }

    Reader r{file, h.bits};
    if (!r.read_projection_bits(6*h.enc_layers)) return SYM_FORMAT;
    bank = r.take<float>(MEL*BINS);
    hann = r.take<float>(FFT);
    conv1 = r.take<float>(C*9);
    b1 = r.take<float>(C);
    conv2 = r.matrix(C, C*9, true);
    b2 = r.take<float>(C);
    conv3 = r.matrix(C, C*9, true);
    b3 = r.take<float>(C);
    subsample = r.matrix(D, C*16, true);
    layers.resize(h.enc_layers);
    for (auto& layer : layers) layer.read(r);
    post.read(r);
    if (h.aligned()) {
      first.w = r.matrix(D, D, true);
      first.b = r.take<float>(D);
      second.w = r.matrix(h.d, D, true);
      second.b = r.take<float>(h.d);
      return r.ok && r.offset == file.size ? SYM_OK : SYM_FORMAT;
    }
    weights = r.take<float>(4);
    for (auto& tap : tap_norm) tap = r.take<float>(D);
    proj_in = r.matrix(h.d*2, D, true);
    proj_out = r.matrix(h.d, h.d, true);
    if (expert_width) {
      language = r.take<float>(3*D);
      expert_in = r.matrix(6*expert_width, D, true);
      expert_out = r.matrix(h.d, 3*expert_width, true);
    }
    outnorm = r.take<float>(h.d);
    readers.resize((h.layers+h.stride-1)/h.stride);
    for (auto& reader : readers) reader.read(r, h.d);
    if (!r.ok || r.offset != file.size) return SYM_FORMAT;
    return SYM_OK;
  }

  struct Pending;
  std::unique_ptr<dictation::Prefix> prefix() override;
  float spectrum(const float* pcm, uint32_t samples, uint32_t offset, uint32_t n, float* out) const;
  Floats mel(const float* pcm, uint32_t samples) const;
  int complete(const float* pcm, uint32_t samples, SpeechInterrupt interrupt, Pending* prefix);
  void subsample_chunk(const float* mel, uint32_t n, uint32_t frames, float* out,
                       SubsampleScratch& work);
  void encode_window(float* in, uint32_t n, float* output, uint32_t first_layer = 0,
                     uint32_t stop_layer = UINT32_MAX);
  int prepare(const float* pcm, uint32_t samples, SpeechInterrupt interrupt) override;
  void clear() override {
    Floats().swap(tokens);
    for (auto& reader : readers) Floats().swap(reader.memory);
    frames = 0;
  }
  const float* projected(uint32_t& count) const noexcept override {
    count = frames;
    return tokens.data();
  }
  void cross(uint32_t i, float* hidden) override;
};

Floats Audio::mel(const float* pcm, uint32_t samples) const {
  const uint32_t n = samples / 160;
  Floats out(size_t(n)*MEL);
  const float peak = spectrum(pcm,samples,0,n,out.data());
  for (float& value : out) value = (std::max(value, peak-8.f)+4.f)*.25f;
  return out;
}

float Audio::spectrum(const float* pcm, uint32_t samples, uint32_t offset, uint32_t n, float* out) const {
  // Centered reflection and the periodic Hann window match the feature extractor used in training.
  Floats cos(FFT*BINS), sin(FFT*BINS);
  for (uint32_t k = 0; k < BINS; ++k) {
    for (uint32_t j = 0; j < FFT; ++j) {
      const double angle = (2. * std::numbers::pi / FFT) * ((j*k) % FFT);
      cos[k*FFT+j] = float(std::cos(angle)) * hann[j];
      sin[k*FFT+j] = float(std::sin(angle)) * hann[j];
    }
  }
  float peak = -10.f;
  for (uint32_t t = 0; t < n; ++t) {
    float frame[FFT], power[BINS];
    for (int j = 0; j < int(FFT); ++j) {
      int a = int(offset+t*160) + j - int(FFT/2);
      if (a < 0) a = -a;
      if (a >= int(samples)) a = int(2*samples)-2-a;
      frame[j] = pcm[a];
    }
    for (uint32_t b = 0; b < BINS; ++b) {
      float re = dot(frame, cos.data()+b*FFT, FFT);
      float im = dot(frame, sin.data()+b*FFT, FFT);
      power[b] = re*re + im*im;
    }
    for (uint32_t m = 0; m < MEL; ++m) {
      const float v = std::log10(std::max(1.e-10f, dot(bank+m*BINS, power, BINS)));
      out[t*MEL+m] = v;
      peak = std::max(peak, v);
    }
  }
  return peak;
}

void Audio::subsample_chunk(const float* mel, uint32_t count, uint32_t valid, float* out,
                            SubsampleScratch& work) {
  // The pretrained convolutions see 100-frame blocks, including zero frames in the last block.
  work.ensure();
  songyan::parallel_chunks(64, 4, [&](uint32_t f_begin, uint32_t f_end) {
    for (uint32_t f = f_begin; f < f_end; ++f) {
      for (int t = 0; t < 50; ++t) {
        float patch[9] = {};
        for (int j = 0; j < 3; ++j) {
          int freq = 2*int(f)+j-1;
          if (freq < 0) continue;
          for (int k = 0; k < 3; ++k) {
            int tick = 2*t+k-1;
            if (tick >= 0 && tick < int(count)) patch[j*3+k] = mel[tick*MEL+freq];
          }
        }
        float* pixel = work.a.data() + (f*50+t)*C;
        for (uint32_t c = 0; c < C; ++c)
          pixel[c] = dot(conv1+c*9, patch, 9)+b1[c];
        gelu_vec(pixel, nullptr, C);
      }
    }
  });
  constexpr uint32_t batch = SubsampleScratch::batch;
  auto convolve = [&](const Floats& src, int height, int width, const QMatrix& w, const float* bias,
                      Floats& dst) {
    int fw = (width+1)/2;
    uint32_t pixels = (height+1)/2 * fw;
    for (uint32_t start = 0; start < pixels; start += batch) {
      uint32_t n = std::min(batch, pixels-start);
      for (uint32_t index = 0; index < n; ++index) {
        int f = (start+index)/fw, t = (start+index)%fw;
        auto* row = work.columns.data()+index*9*C;
        for (int j = 0; j < 3; ++j) {
          int r = 2*f+j-1;
          for (int k = 0; k < 3; ++k, row += C) {
            int s = 2*t+k-1;
            if (r < 0 || s < 0 || s >= width || r >= height) std::fill_n(row, C, 0.f);
            else std::copy_n(src.data()+(r*width+s)*C, C, row);
          }
        }
      }
      float* output = dst.data() + start*C;
      scratch.multiply(w, work.columns.data(), output, n);
      gelu_block(output, bias, n, C);
    }
  };
  convolve(work.a, 64, 50, conv2, b2, work.b);
  convolve(work.b, 32, 25, conv3, b3, work.a);
  for (uint32_t t = 0; t < valid; ++t) {
    for (uint32_t c = 0; c < C; ++c) {
      for (uint32_t f = 0; f < 16; ++f)
        work.b[(t*C+c)*16+f] = work.a[(f*TOKENS+t)*C+c];
    }
  }
  scratch.multiply(subsample, work.b.data(), out, valid);
  const float* pos = subsample_positions();
  for (uint32_t k = 0; k < valid*D; ++k) out[k] += pos[k];
}

void Audio::encode_window(float* input, uint32_t n, float* output,
                          uint32_t first_layer, uint32_t stop_layer) {
  const uint32_t d = h.d;
  Floats a(n*D), b(n*D), c(n*D), tmp(n*FF), accum(n*D);
  float attn[WINDOW];
  uint32_t tap = 0;
  for (uint32_t l = first_layer; l < std::min(h.enc_layers,stop_layer); ++l) {
    auto& e = layers[l];
    e.ln1.run(input, tmp.data(), n);
    e.q.run(scratch, tmp.data(), a.data(), n);
    e.k.run(scratch, tmp.data(), b.data(), n);
    e.v.run(scratch, tmp.data(), c.data(), n);
    for (uint32_t t = 0; t < n; ++t)
      mix_heads(a.data()+t*D, b.data(), c.data(), n, D, tmp.data()+t*D, attn, D);
    e.o.run(scratch, tmp.data(), a.data(), n);
    add(input, a.data(), 1.f, n*D);
    e.ln2.run(input, a.data(), n);
    e.ff1.run(scratch, a.data(), tmp.data(), n);
    for (float& v : tmp) v = gelu(v);
    e.ff2.run(scratch, tmp.data(), a.data(), n);
    add(input, a.data(), 1.f, n*D);
    if (!h.aligned() && l == h.taps[tap]) {
      if (tap == 3) post.run(input, input, n);
      for (uint32_t t = 0; t < n; ++t) {
        norm(input+t*D, tap_norm[tap], a.data(), D, h.eps);
        add(accum.data()+t*D, a.data(), weights[tap], D);
      }
      ++tap;
    }
  }

  if (stop_layer < h.enc_layers) return;
  if (h.aligned()) {
    post.run(input, a.data(), n);
    first.run(scratch, a.data(), b.data(), n);
    for (float& v : b) v = gelu(v);
    second.run(scratch, b.data(), output, n);
    return;
  }
  scratch.multiply(proj_in, accum.data(), tmp.data(), n);
  for (uint32_t t = 0; t < n; ++t) {
    float* row = tmp.data()+2*t*d;
    swiglu(row, row+d, d);
    std::copy_n(row, d, a.data()+t*d);
  }
  scratch.multiply(proj_out, a.data(), output, n);
  if (expert_width) {
    // Reuse the acoustic block's FFN scratch after the shared projection.
    const auto w = expert_width;
    scratch.multiply(expert_in, accum.data(), tmp.data(), n);
    for (uint32_t t = 0; t < n; ++t) {
      float p[3];
      for (uint32_t i = 0; i < 3; ++i) p[i] = dot(accum.data()+t*D, language+i*D, D);
      softmax(p, 3);
      float* row = tmp.data()+t*6*w;
      swiglu(row, row+3*w, 3*w);
      for (uint32_t i = 0; i < 3; ++i)
        for (uint32_t j = 0; j < w; ++j) a[(t*3+i)*w+j] = p[i]*row[i*w+j];
    }
    scratch.multiply(expert_out, a.data(), b.data(), n);
    add(output, b.data(), 1.f, n*d);
  }
  for (uint32_t t = 0; t < n; ++t) norm(output+t*d, outnorm, output+t*d, d, h.eps);
}

// Only SYDR has a window-independent output projection. Keep the single
// recording's raw log spectrum and reuse its buffers for the final pass.
struct Audio::Pending final : dictation::Prefix {
  static constexpr uint32_t seconds = 35, width = CHUNK * (WINDOW / TOKENS);
  static constexpr uint32_t lookahead = FFT/2 - 160;
  Audio& audio;
  Floats raw, encoded, pending;
  SubsampleScratch subsample;
  uint32_t done = 0, chunks = 0, layer = 0;
  float peak = -10.f, frozen = 0.f;
  std::array<float, (seconds*CHUNK+width-1)/width> low{};

  explicit Pending(Audio& net) : audio(net) {
    raw.reserve(seconds*CHUNK*MEL);
    encoded.reserve(seconds*TOKENS*audio.h.d);
  }

  std::span<const float> completed() const override {
    // A later silence cut can shorten the first segment. finish() only
    // retains the contiguous verified prefix before decoder reuse.
    return {encoded.data(),size_t(done)*WINDOW*audio.h.d};
  }

  bool advance(uint32_t samples, const Copy& copy) override {
    const auto n = uint32_t(raw.size()/MEL);
    // The last centered FFT of a block sees 40 samples of the next
    // packet. Reflecting early would change the entire attention window.
    if (samples >= (n+CHUNK)*160+lookahead) {
      const uint32_t left = n ? FFT/2 : 0;
      const uint32_t count = left+CHUNK*160+lookahead;
      Floats pcm(count);
      copy(n*160-left,pcm.data(),count);
      raw.resize((n+CHUNK)*MEL);
      peak = std::max(peak,audio.spectrum(pcm.data(),count,left,CHUNK,raw.data()+n*MEL));
      return true;
    }
    // Speech can start quietly. Rebuild affected windows while listening
    // so a later peak need not move the whole first pass back to release.
    const float floor = (peak-8.f+4.f)*.25f;
    for (uint32_t slot=0; slot<done; ++slot) {
      if (low[slot] >= floor) continue;
      if (slot*WINDOW < screened) invalidate();
      done = slot;
      chunks = layer = 0;
      break;
    }
    if (chunks && floor > low[done]) chunks = layer = 0;
    // Convolutions are local to each second. Only attention needs
    // the full eight seconds, including when release cuts a window short.
    if (chunks < WINDOW/TOKENS) {
      if (n < done*width+(chunks+1)*CHUNK) return false;
      if (!chunks) {
        frozen = peak-8.f;
        low[done] = INFINITY;
        pending.resize(WINDOW*D);
      }
      const float* begin = raw.data() + (done*width+chunks*CHUNK)*MEL;
      Floats frame(CHUNK*MEL);
      for (size_t k = 0; k < frame.size(); ++k) {
        frame[k] = (std::max(begin[k],frozen)+4.f)*.25f;
        low[done] = std::min(low[done],frame[k]);
      }
      audio.subsample_chunk(frame.data(),CHUNK,TOKENS,pending.data()+chunks*TOKENS*D,subsample);
      ++chunks;
      return true;
    }
    // Yield between layers. A release can finish the in-flight projection
    // synchronously without borrowing a thread or a JNI cancellation object.
    if (!layer) encoded.resize((done+1)*WINDOW*audio.h.d);
    audio.encode_window(pending.data(),WINDOW,encoded.data()+done*WINDOW*audio.h.d,layer,layer+1);
    if (++layer == audio.h.enc_layers) {
      ++done;
      layer = chunks = 0;
    }
    return true;
  }

  bool same(uint32_t slot, const Floats& final, uint32_t samples) const {
    if (slot > done || (slot == done && chunks == 0)) return false;
    const uint32_t rows = slot == done ? chunks*CHUNK : width;
    if (samples < (slot*width+rows)*160+lookahead) return false;
    // For an immutable prefix, normalization is a single monotone clamp.
    // Equal normalized minima imply equality everywhere, even if a quiet
    // cut moved left and made the peak lower. Only test the consumed part.
    const auto first = final.begin()+slot*width*MEL;
    return *std::min_element(first,first+rows*MEL) == low[slot];
  }

  Floats features(const float* pcm, uint32_t samples, uint32_t steps, SpeechInterrupt interrupt) {
    const auto kept = std::min(uint32_t(raw.size()/MEL),(samples-lookahead)/160);
    raw.resize(steps*MEL);
    for (uint32_t i = kept; i < steps; i += CHUNK) {
      interrupt();
      audio.spectrum(pcm,samples,i*160,std::min(CHUNK,steps-i),raw.data()+i*MEL);
    }
    const float floor = *std::max_element(raw.begin(),raw.end())-8.f;
    for (auto& value : raw) value = (std::max(value,floor)+4.f)*.25f;
    return std::move(raw);
  }

  int finish(const float* pcm, uint32_t samples, SpeechInterrupt interrupt) override {
    return audio.complete(pcm,samples,interrupt,this);
  }
};

std::unique_ptr<dictation::Prefix> Audio::prefix() {
  return h.aligned() ? std::make_unique<Pending>(*this) : nullptr;
}


int Audio::prepare(const float* pcm, uint32_t samples, SpeechInterrupt interrupt) {
  return complete(pcm,samples,interrupt,nullptr);
}

int Audio::complete(const float* pcm, uint32_t samples, SpeechInterrupt interrupt, Pending* prefix) {
  const uint32_t steps = samples/160;
  frames = (steps/CHUNK)*TOKENS + (steps%CHUNK+7)/8;
  const uint32_t d = h.d;
  Floats encoded;
  if (prefix) encoded.swap(prefix->encoded);
  encoded.resize(frames*d);
  {
    Floats features = prefix ? prefix->features(pcm,samples,steps,interrupt) : mel(pcm,samples);
    Floats acoustic(WINDOW*D);
    SubsampleScratch local_work;
    SubsampleScratch& work = prefix ? prefix->subsample : local_work;
    for (uint32_t start = 0; start < frames; start += WINDOW) {
      interrupt();
      uint32_t count = std::min(WINDOW, frames-start);
      const auto slot = start / WINDOW;
      const bool reusable = prefix && prefix->same(slot,features,samples);
      if (reusable && slot < prefix->done) {
        // A missing earlier slot invalidates every later causal state.
        if (prefix->retained == start) prefix->retained += count;
        continue;
      }
      if (reusable) acoustic.swap(prefix->pending);
      const uint32_t first = reusable ? prefix->chunks * TOKENS : 0;
      for (uint32_t j = first; j < count; j += TOKENS) {
        interrupt();
        uint32_t begin = (start+j)/TOKENS*CHUNK;
        subsample_chunk(features.data()+begin*MEL, std::min(CHUNK, steps-begin),
                        std::min(TOKENS, count-j), acoustic.data()+j*D, work);
      }
      encode_window(acoustic.data(), count, encoded.data()+start*d, reusable ? prefix->layer : 0);
    }
    if (prefix) prefix->subsample.reset();
  }
  if (h.aligned()) {
    tokens.swap(encoded);
    return SYM_OK;
  }
  for (uint32_t j = 0; j < d/2; ++j) {
    float inv = std::pow(10000.f, -2.f*j/d);
    for (uint32_t t = 0; t < frames; ++t) {
      encoded[t*d+j] += std::cos(t*inv);
      encoded[t*d+d/2+j] += std::sin(t*inv);
    }
  }
  for (auto& reader : readers) {
    auto& state = reader.memory;
    state.resize(2*frames*d);
    scratch.multiply(reader.kv, encoded.data(), state.data(), frames);
    for (uint32_t t = 0; t < frames; ++t) {
      auto* k = state.data()+t*2*d;
      for (uint32_t j = 0; j < d; j += HD) norm(k+j, reader.kn, k+j, HD, h.eps);
    }
  }
  x.resize(d);
  q.resize(d);
  y.resize(d);
  p.resize(frames);
  return SYM_OK;
}

void Audio::cross(uint32_t i, float* hidden) {
  const uint32_t d = h.d;
  auto& r = readers[i/h.stride];
  norm(hidden, r.norm_w, x.data(), d, h.eps);
  scratch.multiply(r.q, x.data(), q.data());
  for (uint32_t j = 0; j < d; j += HD) norm(q.data()+j, r.qn, q.data()+j, HD, h.eps);
  const float* memory = r.memory.data();
  mix_heads(q.data(), memory, memory+d, frames, 2*d, y.data(), p.data(), d);
  scratch.multiply(r.out, y.data(), x.data());
  for (uint32_t j = 0; j < d; ++j) hidden[j] += r.gate[j] * x[j];
}

}  // namespace

void gelu_block(float* dst, const float* bias, uint32_t rows, uint32_t cols) {
  if (!rows || !cols) return;
  if (!bias && rows == 1) {
    songyan::parallel_chunks(cols, 4096, [&](uint32_t first, uint32_t end) {
      gelu_vec(dst + first, nullptr, end - first);
    });
    return;
  }
  const uint32_t grain = std::max<uint32_t>(1, 4096 / cols);
  songyan::parallel_chunks(rows, grain, [&](uint32_t first, uint32_t end) {
    for (uint32_t i = first; i < end; ++i)
      gelu_vec(dst + size_t(i) * cols, bias, cols);
  });
}

const float* subsample_positions() {
  static const std::array<float, TOKENS*D> table = [] {
    std::array<float, TOKENS*D> out{};
    for (uint32_t i = 0; i < D/2; ++i) {
      const float inv = std::exp((-std::log(10000.f)/(D/2-1))*i);
      for (uint32_t t = 0; t < TOKENS; ++t) {
        out[t*D+i] = std::sin(t*inv);
        out[t*D+D/2+i] = std::cos(t*inv);
      }
    }
    return out;
  }();
  return table.data();
}

int open_acoustic(const Header& keyboard, const char* path, std::unique_ptr<Acoustic>& out) {
#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
  if (keyboard.enc_layers == 70) return open_ctc(keyboard, path, out);
#endif
  auto audio = std::make_unique<Audio>();
  int status = audio->load(keyboard, path);
  if (!status) out = std::move(audio);
  return status;
}
}  // namespace songyan::mobile
