// Mobile convolutional speech encoder and attention decoder for the
// FireRedASR2-AED weights from FireRedTeam (Apache-2.0).
// https://github.com/FireRedTeam/FireRedASR2S
#include "mobile_conformer.h"
#include "english_numerals.h"
#include "ctc_prefix.h"
#include "songyan_dictation.h"
#include "speech_routing.h"
#include "speech_utf8.h"

#include <atomic>
#include <cstddef>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#include <chrono>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#if defined(__APPLE__) || defined(__ANDROID__)
#include <condition_variable>
#include <mutex>
#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#else
#include <sys/resource.h>
#endif
#endif

namespace songyan::mobile::aed {
using features::Normalization;
using features::Linear;
constexpr uint32_t D = 1280, H = 64, HEADS = D/H, INNER = 4*D;
constexpr uint32_t VOCAB = 8667, KERNEL = 33, TILE = 24;
constexpr uint32_t MAX_FRAMES = 875, MAX_TOKENS = 512;
constexpr uint32_t SOS = 3, EOS = 4;
static_assert(sizeof(PackedKV<H, songyan::SpeechQ4G32>) == 72);

struct Package {
  char magic[4];
  uint32_t version, vocab, dim, heads, encoders, decoders, kernel, start, end, bits, bytes;
  uint64_t size;
  uint32_t english_rank, recovery_bits, reply_rank;
};
static_assert(offsetof(Package, reply_rank) == 64);

// Opening the model maps its header, but the first preview would fault in
// hundreds of MiB one page at a time. Follow the first recording's progress
// with discardable read hints. Never read PCM or call the owner's cancellation
// hook here: on Android that hook holds a thread-local JNI environment.
#if defined(__APPLE__) || defined(__ANDROID__)
class ReadAhead {
  static constexpr size_t batch = 2u << 20, lead = 96u << 20;
  static inline std::atomic_flag busy = ATOMIC_FLAG_INIT;
  const uint8_t* base = nullptr;
  size_t encoder_end = 0, decoder_end = 0, requested = 0;
  bool started = false, stopping = false;
  pthread_t worker{};
  std::mutex lock;
  std::condition_variable changed;

  void run() {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#else
    setpriority(PRIO_PROCESS, 0, 10);
#endif
    std::unique_lock guard(lock);
    for (size_t pos = 0; pos < decoder_end; pos += batch) {
      changed.wait(guard, [&] { return stopping || pos < requested; });
      if (stopping) return;
      guard.unlock();
      // Keep the mapping read-only. No page is pinned or copied into the heap.
      if (madvise(const_cast<uint8_t*>(base + pos), std::min(batch, decoder_end - pos),
                  MADV_WILLNEED)) return;
      guard.lock();
      // Pace only the initial read, while the microphone starts. Once the
      // first encoder layer runs, computation sets the pace.
      if (requested <= lead)
        changed.wait_for(guard, std::chrono::milliseconds(2), [&] { return stopping || requested > lead; });
    }
  }

  void advance(size_t end) {
    // The serial recording owner is the only writer. A later preview can
    // only revisit an already requested range, without waking the worker.
    if (!started || end <= requested) return;
    {
      std::lock_guard guard(lock);
      requested = end;
    }
    changed.notify_one();
  }

 public:
  void start(const uint8_t* data, const uint8_t* embedding, size_t end) {
    if (busy.test_and_set(std::memory_order_acquire)) return;
    base = data;
    encoder_end = size_t(embedding - base);
    decoder_end = end;
    requested = std::min(lead, encoder_end);
    started = pthread_create(&worker, nullptr, [](void* arg) -> void* {
      static_cast<ReadAhead*>(arg)->run();
      busy.clear(std::memory_order_release);
      return nullptr;
    }, this) == 0;
    if (!started) busy.clear(std::memory_order_release);
  }

  void layer(const uint8_t* weights) {
    if (started) advance(std::min(encoder_end, size_t(weights - base) + lead));
  }
  void decode() { advance(decoder_end); }

  ~ReadAhead() {
    if (!started) return;
    {
      std::lock_guard guard(lock);
      stopping = true;
    }
    changed.notify_one();
    pthread_join(worker, nullptr);
  }
};
#else
struct ReadAhead {
  void start(const uint8_t*, const uint8_t*, size_t) {}
  void layer(const uint8_t*) {}
  void decode() {}
};
#endif

const auto& frequencies() {
  static const auto frequency = [] {
    std::array<double, D/2> table;
    for (uint32_t i = 0; i < D/2; ++i) table[i] = std::pow(10000., -2.*i/D);
    return table;
  }();
  return frequency;
}

void sinusoid(float* output, int position) {
  const auto& frequency = frequencies();
  for (uint32_t i = 0; i < D/2; ++i) {
    const double phase = position*frequency[i];
    output[2*i] = float(std::sin(phase));
    output[2*i+1] = float(std::cos(phase));
  }
}

// Relative positions decrease by one at each row. A rotation in double
// precision avoids materializing a second full matrix during encoding.
struct PositionRows {
  std::array<double,D/2> sine, cosine;

  explicit PositionRows(int position) {
    for (unsigned i = 0; i < D/2; ++i) {
      const double phase = position*frequencies()[i];
      sine[i] = std::sin(phase);
      cosine[i] = std::cos(phase);
    }
  }

  void fill(float* target, uint32_t rows) {
    static const PositionRows step(-1);
    for (unsigned j = 0; j < rows; ++j) {
      for (unsigned i = 0; i < D/2; ++i) {
        const double s = sine[i], c = cosine[i];
        target[j*D+2*i] = float(s);
        target[j*D+2*i+1] = float(c);
        sine[i] = s*step.cosine[i]+c*step.sine[i];
        cosine[i] = c*step.cosine[i]-s*step.sine[i];
      }
    }
  }
};

struct Frontend {
  static constexpr uint32_t MELS = 80, CHANNELS = 32, WIDTH = 19;
  const float *mean, *isigma, *filters, *first, *first_bias, *second, *second_bias;
  Linear projection;

  void read(Reader& r) {
    mean = r.take<float>(MELS);
    isigma = r.take<float>(MELS);
    filters = r.take<float>(MELS*256);
    first = r.take<float>(CHANNELS*9);
    first_bias = r.take<float>(CHANNELS);
    second = r.take<float>(CHANNELS*CHANNELS*9);
    second_bias = r.take<float>(CHANNELS);
    projection.read(r, D, WIDTH*CHANNELS);
  }

  static void convolve(const float* src, uint32_t time, uint32_t width, uint32_t channels,
                       const float* kernel, const float* bias, float* dst) {
    const uint32_t height = (time - 1) / 2, bands = (width - 1) / 2;
    const uint32_t rows = 3 * channels, even_stride = bands + 1;
    // Deinterleave all 3 * channels input rows once per output slice so the
    // channel loop uses contiguous unit-stride SIMD loads.
    float even[3 * CHANNELS * (MELS / 2)];
    float odd[3 * CHANNELS * (MELS / 2)];
    for (uint32_t t = 0; t < height; ++t) {
      for (uint32_t ch = 0; ch < channels; ++ch) {
        for (uint32_t j = 0; j < 3; ++j) {
          const auto* x = src + ((2 * t + j) * channels + ch) * width;
          auto* e = even + (ch * 3 + j) * even_stride;
          auto* o = odd + (ch * 3 + j) * bands;
          for (uint32_t b = 0; b < bands; ++b) {
            e[b] = x[2 * b];
            o[b] = x[2 * b + 1];
          }
          e[bands] = x[2 * bands];
        }
      }
      for (uint32_t c = 0; c < CHANNELS; ++c) {
        auto* row = dst + (t * CHANNELS + c) * bands;
        std::fill_n(row, bands, bias[c]);
        for (uint32_t k = 0; k < rows; ++k) {
          const auto* w = kernel + (c * rows + k) * 3;
          const auto* e = even + k * even_stride;
          const auto* o = odd + k * bands;
          const float w0 = w[0], w1 = w[1], w2 = w[2];
          uint32_t b = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
          for (; b + 4 <= bands; b += 4) {
            float32x4_t acc = vld1q_f32(row + b);
            acc = vfmaq_n_f32(acc, vld1q_f32(e + b), w0);
            acc = vfmaq_n_f32(acc, vld1q_f32(o + b), w1);
            acc = vfmaq_n_f32(acc, vld1q_f32(e + b + 1), w2);
            vst1q_f32(row + b, acc);
          }
#elif defined(__AVX2__)
          const __m256 vw0 = _mm256_set1_ps(w0);
          const __m256 vw1 = _mm256_set1_ps(w1);
          const __m256 vw2 = _mm256_set1_ps(w2);
          for (; b + 8 <= bands; b += 8) {
            __m256 acc = _mm256_loadu_ps(row + b);
#if defined(__FMA__) || defined(_MSC_VER)
            acc = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(e + b), acc);
            acc = _mm256_fmadd_ps(vw1, _mm256_loadu_ps(o + b), acc);
            acc = _mm256_fmadd_ps(vw2, _mm256_loadu_ps(e + b + 1), acc);
#else
            acc = _mm256_add_ps(acc, _mm256_mul_ps(vw0, _mm256_loadu_ps(e + b)));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(vw1, _mm256_loadu_ps(o + b)));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(vw2, _mm256_loadu_ps(e + b + 1)));
#endif
            _mm256_storeu_ps(row + b, acc);
          }
#endif
          for (; b < bands; ++b) row[b] += w0 * e[b] + w1 * o[b] + w2 * e[b + 1];
        }
        for (uint32_t b = 0; b < bands; ++b) row[b] = std::max(0.f, row[b]);
      }
    }
  }

  static uint32_t features(const float* pcm, uint32_t samples, const float* mean,
                           const float* isigma, const float* filters, const float* first,
                           const float* first_bias, const float* second,
                           const float* second_bias, float* conv) {
    static const auto spectrum = [] {
      features::Spectrum result(true);
      for (auto& value : result.window) value = std::pow(value, .85f);
      return result;
    }();
    const uint32_t time = 1+(samples-400)/160;
    const uint32_t n = (time+3)/4;
    // A seven-frame receptive field starts at 4*t. Each worker keeps a
    // three-slice rolling buffer and reuses slice 2 as slice 0 on t + 1.
    Floats bands((time+6)*MELS);
    parallel_chunks(time, 32, [&](uint32_t begin, uint32_t end) {
      for (uint32_t t = begin; t < end; ++t) {
        auto* frame = bands.data()+t*MELS;
        spectrum.mel(pcm+t*160, filters, frame);
        for (uint32_t i = 0; i < MELS; ++i) frame[i] = (frame[i]-mean[i])*isigma[i];
      }
    });
    parallel_chunks(n, 16, [&](uint32_t begin, uint32_t end) {
      constexpr uint32_t SLICE = CHANNELS * 39;
      float buffer[3 * SLICE];
      for (uint32_t t = begin; t < end; ++t) {
        if (t == begin) {
          convolve(bands.data() + 4 * t * MELS, 7, MELS, 1, first, first_bias, buffer);
        } else {
          std::memcpy(buffer, buffer + 2 * SLICE, SLICE * sizeof(float));
          convolve(bands.data() + (4 * t + 2) * MELS, 5, MELS, 1, first, first_bias, buffer + SLICE);
        }
        convolve(buffer, 3, 39, CHANNELS, second, second_bias, conv + t * WIDTH * CHANNELS);
      }
    });
    return n;
  }

  uint32_t encode(QuantScratch& q, const float* pcm, uint32_t samples, Floats& x) const {
    const uint32_t time = 1+(samples-400)/160;
    const uint32_t n = (time+3)/4;
    Floats conv(n*WIDTH*CHANNELS);
    features(pcm, samples, mean, isigma, filters, first, first_bias, second, second_bias, conv.data());
    x.resize(n*D);
    projection.apply(q, conv.data(), x.data(), n);
    return n;
  }
};

void swish(float* data, uint32_t count) {
  parallel_chunks(count, 8192, [&](uint32_t begin, uint32_t end) {
    for (uint32_t j = begin; j < end; ++j) data[j] /= 1.f+std::exp(-data[j]);
  });
}

struct Macaron {
  Normalization norm;
  Linear up, down;
  Rank8Delta down_delta;

  void read(Reader& r) {
    norm.read(r, D);
    up.read(r, INNER, D);
    down.read(r, D, INNER);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* input, float* wide,
             bool adapt, uint32_t tile) const {
    // A preview may not have reserved quantization scratch. Let its first
    // down projection grow the buffers in the same order as a single tile.
    if (q.q.capacity() < TILE*INNER) tile = TILE;
    for (uint32_t i = 0; i < n; i += tile) {
      const uint32_t m = std::min(tile, n-i);
      norm.apply(x+i*D, input, m);
      up.apply(q, input, wide, m);
      swish(wide, m*INNER);
      for (uint32_t j = 0; j < m; j += TILE) {
        const auto rows = std::min(TILE, m-j);
        const auto* src = wide+j*INNER;
        down.apply(q, src, input, rows);
        if (adapt && down_delta.down) down_delta.add(q, down.w, src, input, rows);
        add(x+(i+j)*D, input, .5f, rows*D);
      }
    }
  }
};

void read_delta(Reader& r, Rank8Delta& delta, uint32_t width = D) {
  delta.down = r.take<int8_t>(8*width);
  delta.down_scales = r.take<uint16_t>(8);
  delta.up = r.take<int8_t>(D*8);
  delta.up_scales = r.take<uint16_t>(D);
}

struct RelativeAttention {
  Normalization nq, nk, nv;
  QMatrix query, key, value, output, positions;
  Rank8Delta query_delta, value_delta, output_delta;
  const float *u, *v;

  void read(Reader& r) {
    nq.read(r, D);
    nk.read(r, D);
    nv.read(r, D);
    query = r.matrix(D, D);
    key = r.matrix(D, D);
    value = r.matrix(D, D);
    output = r.matrix(D, D);
    positions = r.matrix(D, D);
    u = r.take<float>(D);
    v = r.take<float>(D);
  }

  static QMatrix head_rows(QMatrix matrix, uint32_t first, uint32_t count) {
    const auto offset = first * matrix.cols;
    matrix.rows = count;
    if (matrix.english.up) matrix.english.up += first*matrix.english.row_bytes();
    if (matrix.is_int4) {
      matrix.data += offset / 2;
      matrix.scales_f16 += offset / 32;
      if (matrix.has_scale_delta) matrix.scale_delta += offset / 32;
    } else {
      matrix.data += offset;
      matrix.scales += first;
    }
    return matrix;
  }

  void apply(QuantScratch& scratch, float* x, uint32_t n, const float* pos,
             float* temp, float* keys, float* slab, bool adapt) const {
    // The reader keeps five heads at a time. K, V and all relative
    // positions together then fit in the space of one hidden sequence.
    static_assert(D % (4*H) == 0);
    const uint32_t columns = pos ? D : D/4;
    auto* values = keys + n*columns;
    auto* relative = values + n*columns;
    // Q, K and V have different gains and biases but see the same frames.
    // Reuse the two reductions across all heads, including tiled K and V.
    Normalization::Stats stats[MAX_FRAMES];
    parallel_chunks(n, 6, [&](uint32_t first, uint32_t end) {
      for (uint32_t t = first; t < end; ++t) stats[t] = nq.stats(x+t*D);
    });
    if (pos) {
      nk.apply(x, temp, n, stats);
      scratch.multiply(key, temp, keys, n);
      nv.apply(x, temp, n, stats);
      scratch.multiply(value, temp, values, n);
      if (adapt && value_delta.down) value_delta.add(scratch, value, temp, values, n);
      scratch.multiply(positions, pos, relative, 2*n-1);
    }
    // The feed-forward tile fits more frames here. Longer batches reuse
    // projection weights without growing the shared scratch.
    constexpr uint32_t projection_rows = TILE * (INNER/D);
    constexpr uint32_t LANES = 16;
    const uint32_t stride = ((n+LANES-1)/LANES)*LANES;
    const uint32_t span = 2*stride;
    for (uint32_t start = 0; start < n; start += projection_rows) {
      const uint32_t rows = std::min(projection_rows, n-start);
      nq.apply(x+start*D, slab, rows, stats+start);
      scratch.multiply(query, slab, temp+start*D, rows);
      if (adapt && query_delta.down) query_delta.add(scratch, query, slab, temp+start*D, rows);
    }
    // Reuse the projection tile to pack one head at a time.
    auto* k = slab;
    auto* r = k+H*stride;
    auto* vrows = r+H*span;
    for (uint32_t h = 0; h < D; h += H) {
      const auto local = h % columns;
      if (!pos && !local) {
        PositionRows rows(int(n)-1);
        const auto p = head_rows(positions,h,columns);
        const auto a = head_rows(key,h,columns);
        const auto b = head_rows(value,h,columns);
        for (uint32_t t = 0; t < 2*n-1; t += projection_rows) {
          const auto count = std::min(projection_rows, 2*n-1-t);
          rows.fill(slab, count);
          scratch.multiply(p, slab, relative+t*columns, count);
        }
        for (uint32_t t = 0; t < n; t += projection_rows) {
          const auto count = std::min(projection_rows, n-t);
          nk.apply(x+t*D, slab, count, stats+t);
          scratch.multiply(a, slab, keys+t*columns, count);
          nv.apply(x+t*D, slab, count, stats+t);
          scratch.multiply(b, slab, values+t*columns, count);
          if (adapt && value_delta.down) value_delta.add(scratch, b, slab, values+t*columns, count, h);
        }
      }
      for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t c = 0; c < H; ++c) k[c*stride+j] = keys[j*columns+local+c];
        std::copy_n(values+j*columns+local,H,vrows+j*H);
      }
      for (uint32_t j = 0; j < 2*n-1; ++j)
        for (uint32_t c = 0; c < H; ++c) r[c*span+j] = relative[j*columns+local+c];
      parallel_chunks(n, 24, [&](uint32_t first, uint32_t last) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        // Adjacent queries ask for the same positions shifted by one frame.
        // Reuse each key and position load across them without changing the
        // accumulation order over channels or time.
        constexpr uint32_t ROWS = 4, STRIP = 16;
        static_assert(LANES == 16 && H % STRIP == 0);
        for (uint32_t i = first; i < last; i += ROWS) {
          const auto count = std::min(ROWS, last-i);
          float scores[ROWS][MAX_FRAMES+2*LANES+ROWS];
          float left[ROWS][H], right[ROWS][H];
          uint32_t offset[ROWS];
          for (uint32_t q = 0; q < ROWS; ++q) {
            const uint32_t index = i+std::min(q,count-1);
            const auto* row = temp+index*D+h;
            offset[q] = n-1-index;
            for (uint32_t c = 0; c < H; ++c) {
              left[q][c] = row[c]+u[h+c];
              right[q][c] = row[c]+v[h+c];
            }
          }
          using Tile = float32x4_t[ROWS][LANES/4];
          auto project = [&](const float* matrix, uint32_t pitch, const float query[][H],
                             Tile& result) {
            for (uint32_t c = 0; c < H; ++c) {
              for (uint32_t t = 0; t < LANES/4; ++t) {
                const auto input = vld1q_f32(matrix+c*pitch+4*t);
                for (uint32_t q = 0; q < ROWS; ++q)
                  result[q][t] = vfmaq_n_f32(result[q][t],input,query[q][c]);
              }
            }
          };
          // The first column rounds down by at most LANES-1. The last
          // position fits in the padded span of 2*stride columns.
          const uint32_t begin = offset[count-1]/LANES*LANES;
          const uint32_t end = offset[0]+n;
          for (uint32_t j = begin; j < end; j += LANES) {
            Tile pos{};
            project(r+j,span,right,pos);
            for (uint32_t q = 0; q < ROWS; ++q)
              for (uint32_t t = 0; t < LANES/4; ++t)
                vst1q_f32(scores[q]+(j-begin)+4*t,pos[q][t]);
          }
          // The last vector may extend beyond the last real position.
          for (auto& row : scores) std::fill_n(row+(end-begin),LANES,0.f);
          for (uint32_t j = 0; j < n; j += LANES) {
            Tile content{};
            project(k+j,stride,left,content);
            for (uint32_t q = 0; q < ROWS; ++q) {
              // Moving left in increasing column order preserves unread scores.
              const auto shift = offset[q]-begin;
              for (uint32_t t = 0; t < LANES/4; ++t) {
                auto* dst = scores[q]+j+4*t;
                const auto sum = vaddq_f32(content[q][t],vld1q_f32(dst+shift));
                vst1q_f32(dst,vmulq_n_f32(sum,.125f));
              }
            }
          }
          for (auto& row : scores) softmax(row,n);
          for (uint32_t c = 0; c < H; c += STRIP) {
            float32x4_t sum[ROWS][STRIP/4]{};
            for (uint32_t t = 0; t < n; ++t) {
              for (uint32_t j = 0; j < STRIP/4; ++j) {
                const auto value = vld1q_f32(vrows+t*H+c+4*j);
                for (uint32_t q = 0; q < ROWS; ++q)
                  sum[q][j] = vfmaq_n_f32(sum[q][j],value,scores[q][t]);
              }
            }
            for (uint32_t q = 0; q < count; ++q) {
              auto* row = temp+(i+q)*D+h+c;
              for (uint32_t j = 0; j < STRIP/4; ++j) vst1q_f32(row+4*j,sum[q][j]);
            }
          }
        }
#else
        for (uint32_t i = first; i < last; ++i) {
          auto* row = temp+i*D+h;
          float scores[MAX_FRAMES+LANES];
          const uint32_t offset = n-1-i;
          for (uint32_t j = 0; j < n; j += LANES) {
            float a[LANES] = {}, b[LANES] = {};
            for (uint32_t c = 0; c < H; ++c) {
              const float left = row[c]+u[h+c], right = row[c]+v[h+c];
              for (uint32_t t = 0; t < LANES; ++t) {
                a[t] += left*k[c*stride+j+t];
                b[t] += right*r[c*span+offset+j+t];
              }
            }
            for (uint32_t t = 0; t < LANES; ++t) scores[j+t] = (a[t]+b[t])*.125f;
          }
          softmax(scores,n);
          std::fill_n(row,H,0.f);
          for (uint32_t j = 0; j < n; ++j) add(row,vrows+j*H,scores[j],H);
        }
#endif
      });
    }
    for (uint32_t start = 0; start < n; start += projection_rows) {
      const uint32_t rows = std::min(projection_rows,n-start);
      scratch.multiply(output, temp+start*D, slab, rows);
      if (adapt && output_delta.down) output_delta.add(scratch, output, temp+start*D, slab, rows);
      add(x+start*D, slab, 1.f, rows*D);
    }
  }
};

struct TemporalConv {
  Normalization before, after;
  QMatrix input, output;
  const float* kernel;

  void read(Reader& r) {
    before.read(r, D);
    input = r.matrix(INNER, D);
    kernel = r.take<float>(2*D*KERNEL);
    after.read(r, 2*D);
    output = r.matrix(D, 2*D);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* gated, float* tmp, float* wide) const {
    for (uint32_t i = 0; i < n; i += TILE) {
      const uint32_t rows = std::min(TILE, n-i);
      before.apply(x+i*D, tmp, rows);
      q.multiply(input, tmp, wide, rows);
      parallel_chunks(rows, 4, [&](uint32_t first, uint32_t last) {
        for (uint32_t j = first; j < last; ++j) {
          const auto* unit = wide+j*INNER;
          auto* dst = gated+(i+j)*2*D;
          for (uint32_t c = 0; c < 2*D; ++c) dst[c] = unit[c]/(1.f+std::exp(-unit[c+2*D]));
        }
      });
    }
    // Each worker owns complete channels, so no other worker reads the
    // samples it overwrites. The attention scratch has at least 4*n*H floats.
    constexpr uint32_t lanes = 4;
    constexpr uint32_t strip = H;
    static_assert((2*D) % (lanes*strip) == 0);
    parallel_chunks(lanes, 1, [&](uint32_t first, uint32_t last) {
      auto* result = wide + first*n*strip;
      for (uint32_t c = first*(2*D/lanes); c < last*(2*D/lanes); c += strip) {
        float taps[KERNEL][strip];
        for (uint32_t l = 0; l < strip; ++l)
          for (uint32_t k = 0; k < KERNEL; ++k) taps[k][l] = kernel[(c+l)*KERNEL+k];
        for (uint32_t j = 0; j < n; ++j) {
          const int t = int(j)-int(KERNEL/2);
          const int begin = std::max(0,-t), end = std::min(int(KERNEL), int(n)-t);
          float sums[strip] = {};
          for (int k = begin; k < end; ++k) {
            const auto* frame = gated+(t+k)*2*D+c;
            for (uint32_t l = 0; l < strip; ++l) sums[l] += frame[l]*taps[k][l];
          }
          std::copy_n(sums,strip,result+j*strip);
        }
        for (uint32_t j = 0; j < n; ++j)
          std::copy_n(result+j*strip,strip,gated+j*2*D+c);
      }
    });
    after.apply(gated,gated,n);
    swish(gated, n*2*D);
    // The gated output is half as wide, so the same scratch fits two tiles.
    for (uint32_t i = 0; i < n; i += 2*TILE) {
      const auto count = std::min(2*TILE,n-i);
      q.multiply(output,gated+i*2*D,wide,count);
      add(x+i*D,wide,1.f,count*D);
    }
  }
};

void read_group_scales(Reader& r, QMatrix& w, bool delta) {
  const size_t count = size_t(w.rows)*w.cols/32;
  if (delta) {
    w.scale_delta = r.take<int8_t>(count);
    w.has_scale_delta = true;
  } else {
    w.scales_f16 = r.take<uint16_t>(count);
  }
}

struct EncoderLayer {
  Macaron first, second;
  RelativeAttention attention;
  TemporalConv conv;
  Normalization norm;
  void read(Reader& r) {
    first.read(r);
    attention.read(r);
    conv.read(r);
    second.read(r);
    norm.read(r,D);
  }

  void read_scales(Reader& r, bool delta) {
    for (auto* w : {&first.up.w, &first.down.w, &attention.query, &attention.key,
                    &attention.value, &attention.output, &attention.positions,
                    &conv.input, &conv.output, &second.up.w, &second.down.w})
      read_group_scales(r,*w,delta);
  }
};

enum class SpeechPath { Base, Mixed, English, EnglishReply };

struct MixedSpeech {
  const float *english = nullptr, *reply = nullptr;
  static constexpr uint32_t WIDTH = 32;
  const float *down = nullptr, *bias, *up, *offset, *threshold;

  void read(Reader& r) {
    down = r.take<float>(WIDTH*D);
    bias = r.take<float>(WIDTH);
    up = r.take<float>(2*WIDTH);
    offset = r.take<float>(2);
    threshold = r.take<float>(1);
  }

  bool english_mean(const float* x, uint32_t n) const {
    if (!english || !n) return false;
    float sum = 0;
    for (uint32_t i = 0; i < n; ++i) sum += dot(x+i*D, english+2, D);
    return sum/n + english[0] > 0.f;
  }

  SpeechPath select(const float* x, uint32_t n, EnglishWindow window, bool* english_take = nullptr) const {
    // For each language, logmeanexp(logit) > threshold iff the sum of
    // exp(logit - threshold) exceeds n. Stop when both are certain.
    float totals[2]{}, hidden[WIDTH];
    for (uint32_t i = 0; i < n; ++i) {
      for (uint32_t j = 0; j < WIDTH; ++j) {
        const float z = dot(x+i*D,down+j*D,D)+bias[j];
        hidden[j] = z/(1.f+std::exp(-z));
      }
      for (uint32_t k = 0; k < 2; ++k) {
        const float z = dot(hidden,up+k*WIDTH,WIDTH)+offset[k];
        totals[k] += std::exp(z-*threshold);
      }
      if (totals[0] > n && totals[1] > n) break;
    }
    const bool han = totals[0] > n, latin = totals[1] > n;
    auto likely = [&](const float* gate) {
      float sum = 0;
      for (uint32_t i = 0; i < n; ++i) sum += dot(x+i*D, gate+2, D);
      return sum/n + gate[0] > gate[1];
    };
    const bool mean_en = english && latin && (!han || english_mean(x, n));
    if (english_take) *english_take = mean_en;
    // The reply classifier recovers missed English. Applying it to windows
    // already identified as Latin also changed correct mixed-language text.
    if (window == EnglishWindow::Reply && !latin && reply && likely(reply))
      return SpeechPath::EnglishReply;
    if (window == EnglishWindow::Standard && english && latin) {
      if (!han) return SpeechPath::English;
      // A Latin name can trigger both scripts in an English recording.
      // Override that decision only with independent utterance evidence.
      // Long windows (>10 s) accumulate sporadic han spikes, so fall back to
      // the trained linear gate's natural logistic boundary (raw logit > 0).
      if (likely(english) || (n > 250 && mean_en)) return SpeechPath::English;
    }
    return han && latin ? SpeechPath::Mixed : SpeechPath::Base;
  }
};

struct Encoder {
  Frontend front;
  MixedSpeech mixed;
  std::vector<EncoderLayer> layers;
  std::vector<EncoderLayer> mixed_tail, english_tail, reply_tail;
  void read(Reader& r, unsigned count) {
    front.read(r);
    layers.resize(count);
    for (auto& block : layers) block.read(r);
  }
  uint32_t run(QuantScratch& q, const float* pcm, uint32_t samples, Floats& memory, bool tiled,
               SpeechPath& path, EnglishWindow window, SpeechInterrupt interrupt, ReadAhead* ahead,
               bool* english_take = nullptr) const {
    const uint32_t n = front.encode(q,pcm,samples,memory);
    const uint32_t width = D*n;
    // Reuse attention storage for the convolution and feed-forward tiles.
    // Reserve enough for a padded 16-lane head even at the longest window.
    const uint32_t slab = std::max(TILE*INNER, H*(3*((n+15)/16)*16+n));
    const uint32_t projected = (tiled ? 2 : 5)*width;
    const uint32_t body = std::max(projected, 2*width + TILE*D);
    Floats pos, work(body+slab);
    if (!tiled) {
      pos.resize((2*n-1)*D);
      for (uint32_t i = 0; i < 2*n-1; ++i) sinusoid(pos.data()+i*D, int(n)-1-int(i));
    }
    auto* x = memory.data();
    auto* tmp = work.data();
    auto* shared = tmp+body;
    // The feed-forward pass can borrow both attention buffers. Group
    // whole tiles for the narrow projection only. The wide projection
    // still consumes at most TILE*INNER elements of quantization scratch.
    const auto room = (body+slab) / ((D+INNER)*TILE);
    const auto tile = TILE * std::min(INNER/D, room);
    auto* ffn = tmp + tile*D;
    for (size_t i = 0; i < layers.size(); ++i) {
      interrupt();
      // One decision per window chooses the acoustic tail and decoder.
      if (mixed.down && i == 12) path = mixed.select(x, n, window, english_take);
      const bool adapt = path == SpeechPath::Mixed;
      const auto& tail = path == SpeechPath::EnglishReply ? reply_tail :
                         path == SpeechPath::English ? english_tail : mixed_tail;
      const bool use_tail = i >= 12 && path != SpeechPath::Base && !tail.empty();
      const auto& layer = use_tail ? tail[i-12] : layers[i];
      if (ahead) ahead->layer(layer.first.up.w.data);
      layer.first.apply(q,x,n,tmp,ffn,adapt,tile);
      layer.attention.apply(q,x,n,tiled ? nullptr : pos.data(),tmp,tmp+width,shared,adapt);
      layer.conv.apply(q,x,n,tmp+TILE*D,tmp,shared);
      layer.second.apply(q,x,n,tmp,ffn,adapt,tile);
      layer.norm.apply(x,x,n);
    }
    return n;
  }
};


struct DecoderAttention {
  Normalization norm;
  Linear query, value, out;
  QMatrix key;
  Rank8Delta key_delta, value_delta;

  void read(Reader& r) {
    norm.read(r, D);
    query.read(r, D, D);
    key = r.matrix(D, D);
    value.read(r, D, D);
    out.read(r, D, D);
  }

  template<class KV>
  void project(QuantScratch& q, const float* x, KV* entries, uint32_t n, float* tmp,
               bool adapt, const uint32_t* slots = nullptr,
               size_t slot_stride = 1) const {
    for (uint32_t s = 0; s < n; s += TILE) {
      const uint32_t rows = std::min(TILE, n-s);
      auto entry = [&](uint32_t k) -> KV& {
        // Consecutive time steps of a cross-attention head are scanned for
        // every output token. Causal slots still follow the beam history.
        if (slots) return entries[slots[s+k/HEADS]*slot_stride*HEADS+k%HEADS];
        return entries[(k%HEADS)*n+s+k/HEADS];
      };
      q.multiply(key, x+s*D, tmp, rows);
      if (adapt && key_delta.down) key_delta.add(q, key, x+s*D, tmp, rows);
      parallel_chunks(rows, 6, [&](uint32_t first, uint32_t last) {
        for (uint32_t k = first*HEADS; k < last*HEADS; ++k)
          entry(k).key.store(tmp+k*H);
      });
      value.apply(q, x+s*D, tmp, rows);
      if (adapt && value_delta.down) value_delta.add(q, value.w, x+s*D, tmp, rows);
      parallel_chunks(rows, 6, [&](uint32_t first, uint32_t last) {
        for (uint32_t k = first*HEADS; k < last*HEADS; ++k)
          entry(k).value.store(tmp+k*H);
      });
    }
  }

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  // Three live paths share the same encoded audio. Visit each key and
  // dequantize each value once, keeping separate, time-ordered sums.
  void attend_three(const float* query, const PackedKV<H>* cache,
                    uint32_t length, float* dst) const {
    parallel_chunks(HEADS, 4, [&](uint32_t first, uint32_t end) {
      float scores[3][MAX_FRAMES];
      for (uint32_t head = first; head < end; ++head) {
        const auto* audio = cache+head*length;
        const auto* x = query+head*H;
        const QuantQuery<H> q[] = {QuantQuery<H>(x), QuantQuery<H>(x+D), QuantQuery<H>(x+2*D)};
        for (uint32_t i = 0; i < length; ++i)
          for (unsigned p = 0; p < 3; ++p) scores[p][i] = audio[i].key.dot(q[p])*.125f;
        for (auto& row : scores) softmax(row,length);
        for (uint32_t g = 0; g < H/32; ++g) {
          float sums[3][32]{};
          for (uint32_t i = 0; i < length; ++i) {
            const auto& value = audio[i].value;
            __fp16 scale;
            std::memcpy(&scale, &value.scale[g], sizeof(scale));
            for (uint32_t j = 0; j < 32; ++j) {
              const float code = value.q[g*32+j];
              for (unsigned p = 0; p < 3; ++p)
                sums[p][j] += code*(scores[p][i]*float(scale));
            }
          }
          for (unsigned p = 0; p < 3; ++p)
            std::copy_n(sums[p],32,dst+p*D+head*H+32*g);
        }
      }
    });
  }
#endif

  template<class KV>
  void attend(const float* query_row, const KV* cache, uint32_t length, const uint32_t* history,
              float* dst, size_t slot_stride) const {
    auto attend_heads = [&](uint32_t first, uint32_t end) {
      float scores[MAX_FRAMES];
      for (uint32_t head = first; head < end; ++head) {
        const songyan::QuantQuery<H> q(query_row+head*H);
        auto entry = [&](uint32_t i) -> const KV& {
          return cache[history ? history[i]*slot_stride*HEADS+head : head*length+i];
        };
        for (uint32_t i = 0; i < length; ++i) scores[i] = entry(i).key.dot(q)*.125f;
        softmax(scores, length);
        sum_cached_values<H>(entry,length,scores,dst+head*H);
      }
    };
    // Keep short captions and the much smaller causal history on the
    // calling thread. The existing pool owns disjoint output heads.
    if (history || length < 128) attend_heads(0,HEADS);
    else parallel_chunks(HEADS, 4, attend_heads);
  }
};

struct DecoderLayer {
  DecoderAttention self, cross;
  Normalization norm;
  Linear up, down;

  void read(Reader& r) {
    self.read(r);
    cross.read(r);
    norm.read(r, D);
    up.read(r, INNER, D);
    down.read(r, D, INNER);
  }
};

struct Path {
  ctc::Prefix prefix;
  float logp = 0.f;
  bool done = false;
  bool stalled = false;
  std::vector<uint32_t> tokens, history;
  struct Alternative { uint32_t position, word; };
  std::vector<Alternative> alternatives;
  float score() const {
    return logp/std::pow((6.f+tokens.size())/6.f,.6f);
  }
};

struct Candidate {
  float score;
  uint32_t parent;
  uint32_t word;
};

// A long recording can lose a phrase even when the decoder returned EOS.
// First count acoustic tokens. Only a material gap needs prefix scores.
struct CtcGuide {
  const Linear& projection;
  QuantScratch& scratch;
  const float* memory;
  uint32_t frames;
  Floats normalizers, blank;

  // Each beam considers 12 extensions. Retain a small set of columns
  // instead of materializing a frames-by-vocabulary table on the keyboard.
  struct Column {
    uint32_t word = VOCAB;
    Floats values;
  };
  std::array<Column,48> columns;

  CtcGuide(const Linear& head, QuantScratch& q, const float* x, uint32_t n)
      : projection(head), scratch(q), memory(x), frames(n) {}

  std::span<const float> token(uint32_t word) {
    auto& col = columns[word % columns.size()];
    if (col.word != word) {
      col.values.resize(frames);
      auto row = RelativeAttention::head_rows(projection.w,word,1);
      for (uint32_t i=0; i<frames; i+=TILE) {
        const auto width = std::min(frames-i,TILE);
        scratch.multiply(row,memory+size_t(i)*D,col.values.data()+i,width);
      }
      for (uint32_t t=0; t<frames; ++t)
        col.values[t] = col.values[t] + projection.bias[word] - normalizers[t];
      col.word = word;
    }
    return col.values;
  }

  template<class Emit>
  bool greedy(SpeechInterrupt interrupt, Emit emit) {
    Floats tile(TILE*VOCAB);
    uint32_t last = 0;
    for (uint32_t i=0; i<frames; i+=TILE) {
      interrupt();
      const uint32_t width = std::min(frames-i,TILE);
      projection.apply(scratch,memory+size_t(i)*D,tile.data(),width);
      for (uint32_t j=0; j<width; ++j) {
        const auto* row = tile.data()+j*VOCAB;
        auto word = uint32_t(std::max_element(row,row+VOCAB)-row);
        // Keep the previous label across tiles. A blank allows a repeat.
        if (word && word != last && emit(word)) return true;
        last = word;
      }
    }
    return false;
  }

  bool needs_retry(size_t words, SpeechInterrupt interrupt) {
    size_t count = 0;
    return greedy(interrupt,[&](uint32_t) { return 5*words < 4*(++count); });
  }

  void prepare(SpeechInterrupt interrupt) {
    normalizers.resize(frames);
    blank.resize(frames);
    Floats tile(TILE*VOCAB);
    for (uint32_t i=0; i<frames; i+=TILE) {
      interrupt();
      const uint32_t width = std::min(frames-i,TILE);
      projection.apply(scratch,memory+size_t(i)*D,tile.data(),width);
      for (uint32_t j=0; j<width; ++j) {
        const auto* row = tile.data()+j*VOCAB;
        const float peak = *std::max_element(row,row+VOCAB);
        float sum = 0;
        for (uint32_t z=0; z<VOCAB; ++z) sum += std::exp(row[z]-peak);
        normalizers[i+j] = peak + std::log(sum);
        blank[i+j] = row[0] - normalizers[i+j];
      }
    }
  }

  void expand(const Path& parent, uint32_t slot, uint32_t beam, float* scores,
              float maximum, float norm, std::vector<Candidate>& choices) {
    const auto last = parent.tokens.empty() ? SOS : parent.tokens.back();
    const auto start = choices.size();
    for (unsigned i=0; i<=12; ++i) {
      const auto word = i==12 ? EOS : uint32_t(std::max_element(scores+EOS+1,scores+VOCAB)-scores);
      const float attention = (scores[word]-maximum)*.8f - norm;
      scores[word] = -std::numeric_limits<float>::infinity();
      const auto mass = word==EOS ? parent.prefix.end() : parent.prefix.score(token(word),word==last);
      if (!std::isfinite(mass)) continue;
      const float score = parent.logp + .8f*attention + .2f*(mass-parent.prefix.log_mass());
      choices.push_back({score,slot,word});
    }
    if (choices.size() > start+beam) {
      std::partial_sort(choices.begin()+start,choices.begin()+start+beam,choices.end(),
                        [](auto a,auto b) { return a.score > b.score; });
      choices.resize(start+beam);
    }
  }
};

struct Decoder {
  using FinalChoices = std::vector<std::vector<uint32_t>>;
  QMatrix embedding;
  std::vector<DecoderLayer> layers;
  Normalization final_norm;

  void read(Reader& r, uint32_t count) {
    embedding = r.matrix(VOCAB, D);
    layers.resize(count);
    for (auto& layer : layers) layer.read(r);
    final_norm.read(r,D);
  }

  void read_scales(Reader& r, bool delta) {
    for (auto& layer : layers) {
      for (auto* a : {&layer.self, &layer.cross}) {
        read_group_scales(r,a->query.w,delta);
        read_group_scales(r,a->key,delta);
        read_group_scales(r,a->value.w,delta);
        read_group_scales(r,a->out.w,delta);
      }
      read_group_scales(r,layer.up.w,delta);
      read_group_scales(r,layer.down.w,delta);
    }
  }

  template<class Group>
  Path run(QuantScratch& q, Floats& memory, uint32_t n, uint32_t beam, bool adapt, bool can_split,
           SpeechInterrupt interrupt, FinalChoices* review, bool retain_memory,
           CtcGuide* guide = nullptr, const float* reply_bias = nullptr) const {
    using KV = PackedKV<H,Group>;
    using Cache = KVPages<H,Group>;
    const uint32_t cap = std::min(n,MAX_TOKENS);
    // Each new live path adds one row. Beam reordering only copies the
    // ancestry indices; siblings continue to share all their earlier keys.
    // Keep all layers of one live slot together. A short utterance then
    // touches a dense prefix of the reserved self-attention pages.
    const size_t audio_stride = size_t(n)*HEADS;
    Cache causal(size_t(beam)*cap*layers.size()*HEADS), audio(layers.size()*audio_stride);
    {
      Floats scratch(TILE*D);
      for (size_t j = 0; j < layers.size(); ++j) {
        interrupt();
        layers[j].cross.project(q, memory.data(), audio.data()+j*audio_stride, n, scratch.data(), adapt);
      }
    }
    if (!retain_memory) Floats().swap(memory);
    Floats states(beam*D), pre(beam*D), queries(beam*D), wide(beam*INNER), logits(beam*VOCAB);
    std::vector<Path> paths(1);
    if (guide) paths.front().prefix = ctc::Prefix(guide->blank);
    std::vector<Candidate> choices;
    choices.reserve(beam*beam);
    std::vector<uint8_t> busy(beam*cap);
    std::vector<uint32_t> slots(beam);
    for (uint32_t t = 0; t < cap; ++t) {
      interrupt();
      choices.clear();
      std::vector<uint32_t> live;
      // The normalization buffer is idle until all live inputs are ready.
      sinusoid(pre.data(),int(t));
      // Siblings often choose the same prefix. Reuse orphaned rows before
      // touching more pages of the cache.
      std::fill(busy.begin(),busy.end(),0);
      for (const auto& p : paths)
        if (!p.done) for (auto row : p.history) busy[row] = 1;
      uint32_t next_row = 0;
      for (uint32_t i = 0; i < paths.size(); ++i) {
        auto& p = paths[i];
        if (p.done) {
          choices.push_back({p.logp,i,EOS});
          continue;
        }
        auto* hidden = states.data()+live.size()*D;
        embedding.unpack_group32_row(t ? p.tokens.back() : SOS, hidden);
        for (uint32_t k = 0; k < D; ++k)
          hidden[k] = hidden[k]*std::sqrt(float(D))+pre[k];
        while (busy[next_row]) ++next_row;
        slots[live.size()] = next_row;
        p.history.push_back(next_row++);
        live.push_back(i);
      }
      if (live.empty()) break;
      const uint32_t m = uint32_t(live.size());
      for (size_t j = 0; j < layers.size(); ++j) {
        const auto& layer = layers[j];
        auto attention = [&](const DecoderAttention& a, KV* cache, bool self) {
          a.norm.apply(states.data(), pre.data(), m);
          a.query.apply(q,pre.data(),queries.data(),m);
          if (self)
            a.project(q,pre.data(),cache,m,wide.data(),false,slots.data(),layers.size());
          auto attend = [&] {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
            if constexpr (std::is_same_v<Group, Q8G32<H>>) {
              if (!self && n >= 128 && m == 3)
                return a.attend_three(queries.data(),cache,n,wide.data());
            }
#endif
            for (uint32_t i = 0; i < m; ++i)
              a.attend(queries.data()+i*D,cache,self ? t+1 : n,
                       self ? paths[live[i]].history.data() : nullptr,
                       wide.data()+i*D, layers.size());
          };
          attend();
          a.out.apply(q,wide.data(),pre.data(),m);
          add(states.data(), pre.data(), 1.f,m*D);
        };
        attention(layer.self,causal.data()+j*HEADS,true);
        attention(layer.cross,audio.data()+j*audio_stride,false);
        layer.norm.apply(states.data(),pre.data(),m);
        layer.up.apply(q,pre.data(),wide.data(),m);
        parallel_chunks(m*INNER, 4096, [&](uint32_t first, uint32_t end) {
          for (uint32_t k = first; k < end; ++k)
            wide[k] *= .5f*std::erfc(-wide[k]*.7071067811865475f);
        });
        layer.down.apply(q,wide.data(),pre.data(),m);
        add(states.data(),pre.data(),1.f,m*D);
      }
      final_norm.apply(states.data(),pre.data(),m);
      q.multiply(embedding,pre.data(),logits.data(),m);
      for (uint32_t i = 0; i < m; ++i) {
        const uint32_t p = live[i];
        auto* scores = logits.data()+i*VOCAB;
        if (reply_bias)
          for (uint32_t w = 0; w < VOCAB; ++w) scores[w] += reply_bias[w];
        // Match the reference smoothing temperature before normalizing beams.
        const float maximum = *std::max_element(scores,scores+VOCAB);
        float norm = 0;
        if (beam > 1) {
          for (uint32_t w = 0; w < VOCAB; ++w) norm += std::exp((scores[w]-maximum)*.8f);
          norm = std::log(norm);
        }
        if (guide) {
          guide->expand(paths[p],p,beam,scores,maximum,norm,choices);
          continue;
        }
        for (uint32_t b = 0; b < beam; ++b) {
          const auto word = uint32_t(std::max_element(scores,scores+VOCAB)-scores);
          const float logp = paths[p].logp + (scores[word]-maximum)*.8f - norm;
          choices.push_back({logp,p,word});
          scores[word] = -std::numeric_limits<float>::infinity();
        }
      }
      // CTC can rule out every continuation of an overlong prefix.
      if (guide && choices.size() < beam) return {};
      std::partial_sort(choices.begin(),choices.begin()+beam,choices.end(),
                        [](auto a, auto b) { return a.score > b.score; });
      std::vector<Path> next;
      next.reserve(beam);
      for (uint32_t j = 0; j < beam; ++j) {
        auto [logp,p,w] = choices[j];
        auto& child = next.emplace_back(paths[p]);
        child.logp = logp;
        child.done = w == EOS;
        if (review && t && !paths[p].done && child.tokens.back()>EOS) {
          // A near tie on the previous word can vanish when the next word
          // arrives. Compare siblings sharing the same prefix cache row and
          // require both paths to support the selected continuation or EOS.
          for (const auto& other : choices) {
            const auto& sibling = paths[other.parent];
            if (other.parent==p || other.word!=w || sibling.done || sibling.tokens.back()<=EOS ||
                sibling.history[t-1]!=child.history[t-1]) continue;
            if (std::abs(child.logp-other.score)<=SpeechReview::gap &&
                std::abs(paths[p].logp-sibling.logp)<=SpeechReview::gap)
              child.alternatives.push_back({t-1,sibling.tokens.back()});
          }
        }
        if (!child.done) {
          if (guide) {
            const bool repeated = !child.tokens.empty() && w==child.tokens.back();
            child.prefix = paths[p].prefix.extend(guide->token(w),guide->blank,repeated);
          }
          child.tokens.push_back(w);
          if (can_split && stalled_tail(child.tokens)) child.stalled = true;
        }
      }
      paths.swap(next);
      // Give the other beams a chance to finish normally.
      if (can_split && std::all_of(paths.begin(),paths.end(),[](const Path& p) { return p.stalled; }))
        break;
    }
    const auto best = std::max_element(paths.begin(),paths.end(),[](const auto& a, const auto& b) {
      return a.score() < b.score();
    });
    if (review && best->done && !best->stalled) {
      // The final score includes a length penalty. It can suggest options on
      // tap but cannot establish the local ambiguity needed for a highlight.
      const float floor = best->score()-SpeechReview::gap;
      for (auto it=paths.begin(); it!=paths.end(); ++it)
        if (it!=best && it->done && !it->stalled && it->score()>=floor)
          review->push_back(std::move(it->tokens));
    }
    return std::move(*best);
  }
};

int ctc_language(const Linear& ctc, QuantScratch& q, const float* memory, uint32_t n,
                 const uint32_t* offsets, const char* pieces, int expected) {
  Floats scores(TILE*VOCAB);
  ScriptEvidence evidence;
  uint32_t previous = 0;
  for (uint32_t start = 0; start < n; start += TILE) {
    const auto rows = std::min(TILE,n-start);
    ctc.apply(q,memory+start*D,scores.data(),rows);
    for (uint32_t i = 0; i < rows; ++i) {
      const auto* row = scores.data()+i*VOCAB;
      const auto id = uint32_t(std::max_element(row,row+VOCAB)-row);
      if (id == previous) continue;
      previous = id;
      if (id) evidence.observe({pieces+offsets[id],offsets[id+1]-offsets[id]});
      if ((expected == SYM_DICTATION_ENGLISH && evidence.han) ||
          (expected == SYM_DICTATION_MANDARIN && evidence.words > 1)) return SYM_DICTATION_OTHER;
    }
  }
  return evidence.language();
}

struct ScriptProbe {
  const float *down, *bias, *up, *offset, *threshold;
  void read(Reader& r) {
    down = r.take<float>(1024*96);
    bias = r.take<float>(96);
    up = r.take<float>(3*96);
    offset = r.take<float>(3);
    threshold = r.take<float>(2);
  }
  bool accepts(const float* memory,uint32_t n,int language) const {
    ForeignSpeech evidence;
    for (uint32_t t=0; t<n; ++t) {
      float hidden[96], logits[3];
      for (uint32_t j=0; j<96; ++j) {
        float x = dot(memory+t*1024,down+j*1024,1024)+bias[j];
        hidden[j] = x/(1.f+std::exp(-x));
      }
      for (uint32_t i=0; i<3; ++i) logits[i] = dot(hidden,up+i*96,96)+offset[i];
      if (evidence.observe(logits,language)>threshold[language-1]) return false;
    }
    return true;
  }
};

template<uint32_t Dim, uint32_t HIDDEN, uint32_t Outputs>
struct AcousticProbe {
  static constexpr uint32_t WIDTH = 3*Dim;
  const float *center, *sigma, *down, *bias, *up, *offset;

  int load(const Mapped& file, const char* kind, ScriptProbe* script = nullptr) {
    struct Layout {
      char magic[4];
      uint32_t version, dim, hidden;
      uint64_t bytes;
    } h;
    std::memcpy(&h,file.data,sizeof(h));
    if (std::memcmp(h.magic,kind,4) || h.version!=1 || h.dim!=Dim ||
        h.hidden!=HIDDEN || h.bytes!=file.size) return SYM_FORMAT;
    Reader r{file,32};
    center = r.take<float>(WIDTH);
    sigma = r.take<float>(WIDTH);
    down = r.take<float>(WIDTH*HIDDEN);
    bias = r.take<float>(HIDDEN);
    up = r.take<float>(Outputs*HIDDEN);
    offset = r.take<float>(Outputs);
    if (script) script->read(r);
    return r.ok && r.offset==file.size ? SYM_OK : SYM_FORMAT;
  }

  std::array<float,Outputs> logits(const float* memory, uint32_t n) const {
    float features[WIDTH]{}, hidden[HIDDEN];
    auto* mean = features;
    auto* deviation = features+Dim;
    auto* movement = features+2*Dim;
    for (uint32_t i = 0; i < n; ++i) {
      const auto* row = memory+i*Dim;
      for (uint32_t j = 0; j < Dim; ++j) {
        mean[j] += row[j];
        deviation[j] += row[j]*row[j];
      }
      if (i) {
        const auto* prev = row-Dim;
        for (uint32_t j = 0; j < Dim; ++j) movement[j] += std::abs(row[j]-prev[j]);
      }
    }
    for (uint32_t j = 0; j < Dim; ++j) {
      mean[j] /= n;
      deviation[j] = std::sqrt(std::max(0.f,deviation[j]/n-mean[j]*mean[j]));
      movement[j] /= n-1;
    }
    for (uint32_t j = 0; j < WIDTH; ++j) features[j] = (features[j]-center[j])/sigma[j];
    for (uint32_t j = 0; j < HIDDEN; ++j) {
      const float z = dot(features,down+j*WIDTH,WIDTH)+bias[j];
      hidden[j] = z/(1.f+std::exp(-z));
    }
    std::array<float,Outputs> result;
    for (uint32_t i=0; i<Outputs; ++i) result[i]=dot(hidden,up+i*HIDDEN,HIDDEN)+offset[i];
    return result;
  }
};

struct Activity : AcousticProbe<D,48,1> {
  Mapped file;
  int open(const char* path) {
    const int rc = file.open_file(path);
    return rc ? rc : load(file,"SYAV");
  }
};

struct SpeechGate {
  static constexpr uint32_t R = 64;
  Mapped file;
  using Quick = AcousticProbe<1024,96,2>;
  std::unique_ptr<Quick> early;
  std::unique_ptr<ScriptProbe> script;
  Linear ctc;
  const float *down, *bias, *up, *offset, *threshold;

  int open(const char* path) {
    int rc = file.open_file(path);
    if (rc) return rc;
    if (!std::memcmp(file.data,"SYAF",4) || !std::memcmp(file.data,"SYAT",4)) {
      early = std::make_unique<Quick>();
      if (!std::memcmp(file.data,"SYAT",4)) script = std::make_unique<ScriptProbe>();
      return early->load(file,script ? "SYAT" : "SYAF",script.get());
    }
    struct Layout {
      char magic[4];
      uint32_t version, vocab, dim, hidden, bits;
      uint64_t bytes;
    } h;
    std::memcpy(&h,file.data,sizeof(h));
    if (std::memcmp(h.magic,"SYAG",4) || h.version!=1 || h.vocab!=VOCAB || h.dim!=D ||
        h.hidden!=R || h.bits!=4 || h.bytes!=file.size) return SYM_FORMAT;
    Reader r{file,h.bits};
    down = r.take<float>(R*D);
    bias = r.take<float>(R);
    up = r.take<float>(2*R);
    offset = r.take<float>(2);
    threshold = r.take<float>(2);
    ctc.read(r,VOCAB,D);
    return r.ok && r.offset==file.size ? SYM_OK : SYM_FORMAT;
  }

  int early_language(const float* x, uint32_t rows) const {
    const auto z = early->logits(x,rows);
    if ((z[0]<0) == (z[1]<0)) return SYM_DICTATION_OTHER;
    const int prediction = z[0]<0 ? SYM_DICTATION_MANDARIN : SYM_DICTATION_ENGLISH;
    // A monolingual decoder can drop the foreign word even at high confidence.
    if (script && !script->accepts(x,rows,prediction)) return SYM_DICTATION_OTHER;
    return prediction;
  }

  int predict(QuantScratch& q, const float* memory, uint32_t n,
              const uint32_t* offsets, const char* pieces) const {
    float pooled[D]{}, hidden[R];
    for (uint32_t i = 0; i < n; ++i) add(pooled,memory+i*D,1.f,D);
    for (float& x : pooled) x /= n;
    for (uint32_t i = 0; i < R; ++i) {
      const float z = dot(pooled,down+i*D,D)+bias[i];
      hidden[i] = z/(1.f+std::exp(-z));
    }
    const bool mandarin = dot(hidden,up,R)+offset[0] < threshold[0];
    const bool english = dot(hidden,up+R,R)+offset[1] < threshold[1];
    if (mandarin == english) return SYM_DICTATION_OTHER;
    const auto expected = mandarin ? SYM_DICTATION_MANDARIN : SYM_DICTATION_ENGLISH;
    const int actual = ctc_language(ctc,q,memory,n,offsets,pieces,expected);
    return expected == actual ? actual : SYM_DICTATION_OTHER;
  }
};

struct English {
  Mapped file;
  Linear ctc;
  std::unique_ptr<conformer::Decoder> decoder;

  int load(const char* path) {
    int rc = file.open_file(path);
    if (rc != SYM_OK) return rc;
    Header h;
    if (file.size < sizeof(h)) return SYM_FORMAT;
    std::memcpy(&h,file.data,sizeof(h));
    if (std::memcmp(h.magic,"SYAE",4) || h.version != 1 || h.vocab != VOCAB ||
        h.d != D || h.bytes != file.size || h.bits != 4 || h.enc_layers != 24 ||
        h.enc_dim != 768) return SYM_FORMAT;
    Reader r{file,h.bits};
    ctc.read(r,VOCAB,D);
    decoder = conformer::read_transcription(r,h);
    return r.ok && r.offset == file.size && decoder ? SYM_OK : SYM_FORMAT;
  }

  bool accepts(QuantScratch& q, const float* memory, uint32_t n,
               const uint32_t* offsets, const char* pieces) const {
    return ctc_language(ctc,q,memory,n,offsets,pieces,SYM_DICTATION_ENGLISH)==SYM_DICTATION_ENGLISH;
  }
};

}  // namespace songyan::mobile::aed

namespace songyan::mobile {

void aed_convolve(const float* src, uint32_t time, uint32_t width, uint32_t channels,
                  const float* kernel, const float* bias, float* dst) {
  aed::Frontend::convolve(src, time, width, channels, kernel, bias, dst);
}

uint32_t aed_frontend_features(const float* pcm, uint32_t samples, const float* mean,
                               const float* isigma, const float* filters, const float* first,
                               const float* first_bias, const float* second,
                               const float* second_bias, float* conv) {
  return aed::Frontend::features(pcm, samples, mean, isigma, filters, first, first_bias,
                                 second, second_bias, conv);
}

}  // namespace songyan::mobile

struct sym_speech_router {
  songyan::mobile::aed::SpeechGate gate;
  sym_dictation* reader = nullptr;
  ~sym_speech_router() { sym_dictation_close(reader); }
};

struct RecordingRoute {
  sym_speech_router* router;
  songyan::mobile::SpeechInterrupt interrupt;
  songyan::mobile::aed::RecordingChoice choice;
  std::unique_ptr<songyan::mobile::dictation::Prefix> prefix;
  int status = SYM_OK;

  std::string try_read(songyan::QuantScratch& q, const float* memory, uint32_t n,
                       const uint32_t* offsets, const char* pieces, const float* pcm, uint32_t count,
                       songyan::mobile::SpeechReview* review) {
    int prediction = SYM_DICTATION_OTHER;
    int language = SYM_DICTATION_OTHER, stop = SYM_EOS;
    std::string candidate;
    const auto before = review ? review->edits.size() : 0;
    auto& gate = router->gate;
    auto compatible = [&] { return prediction && (!choice.language || prediction==choice.language); };
    if (count >= 15*16000) {
      if (!gate.early) prediction = gate.predict(q,memory,n,offsets,pieces);
      if (gate.early || compatible()) {
        auto check = [&](const float* x, uint32_t rows) {
          using songyan::mobile::dictation::mode_for_language;
          if (!gate.early) return mode_for_language(prediction);
          prediction = gate.early_language(x,rows);
          return mode_for_language(compatible() ? prediction : SYM_DICTATION_OTHER);
        };
        // Only the final acceptance may advance the recording's language
        // state. Reject a doomed prefix without publishing a partial result.
        auto check_text = [&, partial=choice](int decoder, std::string_view chunk) mutable {
          return decoder == prediction && partial.allows_text(decoder,chunk,bool(gate.early),false);
        };
        status = songyan::mobile::dictation::read_screened(router->reader,pcm,count,
                                                            candidate,stop,language,check,interrupt,
                                                            review,std::move(prefix),check_text);
        if (status) return {};
      }
    }
    if (!choice.accept(prediction,language,stop,candidate,bool(gate.early))) {
      if (review) review->edits.resize(before);
      return {};
    }
    if (review) review->source += candidate;
    return candidate;
  }
};

struct sym_aed {
  using Window = songyan::mobile::aed::SpeechWindow;
  songyan::mobile::SpeechInterrupt interrupt;
  songyan::mobile::Mapped file;
  const uint32_t* offsets;
  const char* pieces;
  songyan::mobile::aed::Encoder encoder;
  songyan::mobile::aed::Decoder decoder;
  size_t decoder_end = 0;
  mutable std::atomic<bool> decoded{false};
  std::unique_ptr<songyan::mobile::aed::Decoder> mixed_decoder, english_decoder;
  const float* reply_bias = nullptr;
  std::unique_ptr<songyan::mobile::aed::Activity> activity;
  std::optional<songyan::mobile::features::Linear> recovery;
  std::unique_ptr<songyan::mobile::aed::English> english;

  void read_english(songyan::mobile::Reader& reader, uint32_t rank, bool reply) {
    using namespace songyan::mobile::aed;
    auto& classifier = reply ? encoder.mixed.reply : encoder.mixed.english;
    classifier = reader.take<float>(D+2);
    auto update = [&](songyan::QMatrix& matrix) {
      auto& delta = matrix.english;
      delta.rank = rank;
      delta.down = reader.take<int8_t>(rank*matrix.cols);
      delta.scales = reader.take<float>(rank);
      delta.up = reader.take<uint8_t>(matrix.rows*delta.row_bytes());
    };
    // Keep the original vocabulary and biases shared. Only the last
    // four encoder layers and the decoder projections have residuals.
    if (reply) {
      reply_bias = reader.take<float>(VOCAB);
    } else {
      english_decoder = std::make_unique<Decoder>(decoder);
      for (auto& layer : english_decoder->layers) {
        for (auto* a : {&layer.self, &layer.cross}) {
          update(a->query.w);
          update(a->key);
          update(a->value.w);
          update(a->out.w);
        }
        update(layer.up.w);
        update(layer.down.w);
      }
    }
    auto& tail = reply ? encoder.reply_tail : encoder.english_tail;
    tail.assign(encoder.layers.begin()+12, encoder.layers.end());
    for (auto& layer : tail) {
      auto& a = layer.attention;
      for (auto* w : {&layer.first.up.w, &layer.first.down.w, &a.query, &a.key, &a.value,
                      &a.output, &a.positions, &layer.second.up.w, &layer.second.down.w})
        update(*w);
    }
  }

  int load(const char* path) {
    using namespace songyan::mobile::aed;
    int rc = file.open_file(path);
    if (rc != SYM_OK) return rc;
    if (file.size < 128) return SYM_FORMAT;
    Package h;
    std::memcpy(&h,file.data,sizeof(h));
    if (std::memcmp(h.magic,"SYAD",4) || h.version < 1 || h.version > 9 || h.vocab != VOCAB ||
        h.dim != D || h.heads != HEADS || h.kernel != KERNEL || (h.bits != 4 && h.bits != 8) ||
        !h.encoders || h.encoders > 16 || !h.decoders || h.decoders > 16 ||
        h.start != SOS || h.end != EOS || h.size != file.size) return SYM_FORMAT;
    songyan::mobile::Reader r{file,h.bits};
    offsets = r.take<uint32_t>(VOCAB+1);
    pieces = r.take<char>(h.bytes);
    if (!r.ok || offsets[0] || offsets[VOCAB] != h.bytes ||
        !std::is_sorted(offsets,offsets+VOCAB+1)) return SYM_FORMAT;
    encoder.read(r,h.encoders);
    r.bits = 4;
    decoder.read(r,h.decoders);
    decoder_end = r.offset;
    if (h.version == 7) {
      if (h.encoders != 16 || h.decoders != 16 || h.bits != 4) return SYM_FORMAT;
      // Only audio projections change. All beam hypotheses reuse the
      // same adapted cross-attention cache for the entire utterance.
      for (uint32_t i = 12; i < 16; ++i) {
        auto& a = encoder.layers[i].attention;
        read_delta(r, a.query_delta);
        read_delta(r, a.value_delta);
        read_delta(r, a.output_delta);
      }
      for (uint32_t i = 12; i < 16; ++i) {
        read_delta(r, encoder.layers[i].first.down_delta, INNER);
        read_delta(r, encoder.layers[i].second.down_delta, INNER);
      }
      for (auto& layer : decoder.layers) {
        read_delta(r, layer.cross.key_delta);
        read_delta(r, layer.cross.value_delta);
      }
    } else if (h.version >= 5) {
      if (h.encoders != 16 || h.decoders != 16 || h.bits != 4) return SYM_FORMAT;
      // Copy only descriptors. Codes, biases, and the tied vocabulary share
      // read-only pages. Concurrent recordings can choose different scales.
      const bool delta = h.version >= 8;
      if (h.version == 6 || delta) {
        encoder.mixed_tail.assign(encoder.layers.begin()+12,encoder.layers.end());
        for (auto& layer : encoder.mixed_tail) layer.read_scales(r,delta);
      }
      mixed_decoder = std::make_unique<Decoder>(decoder);
      mixed_decoder->read_scales(r,delta);
    } else if (h.version == 4) {
      if (h.encoders != 16 || h.decoders != 16 || h.bits != 4) return SYM_FORMAT;
      for (uint32_t i : {12u, 13u}) {
        auto& a = encoder.layers[i].attention;
        read_delta(r, a.value_delta);
        read_delta(r, a.output_delta);
      }
      read_delta(r, encoder.layers.back().first.down_delta, INNER);
      read_delta(r, encoder.layers.back().second.down_delta, INNER);
      read_delta(r, decoder.layers[8].cross.value_delta);
      read_delta(r, decoder.layers[10].cross.key_delta);
      read_delta(r, decoder.layers[10].cross.value_delta);
    } else if (h.version >= 2) {
      if (h.encoders < 4 || h.decoders < 2 || h.bits != 4) return SYM_FORMAT;
      for (uint32_t i = h.encoders-4; i < h.encoders; ++i) {
        auto& a = encoder.layers[i].attention;
        read_delta(r, a.query_delta);
        read_delta(r, a.value_delta);
      }
      for (uint32_t i = h.decoders-2; i < h.decoders; ++i) {
        auto& a = decoder.layers[i].cross;
        read_delta(r, a.key_delta);
        read_delta(r, a.value_delta);
      }
    }
    if (h.version >= 3) {
      if (h.encoders != 16) return SYM_FORMAT;
      encoder.mixed.read(r);
      if (h.version == 9) {
        // The original rank-16 files left this header word at zero.
        const auto rank = h.english_rank ? h.english_rank : 16u;
        if (rank != 8 && rank != 16) return SYM_FORMAT;
        read_english(r, rank, false);
        if (h.recovery_bits) {
          if (h.recovery_bits != 4) return SYM_FORMAT;
          recovery.emplace().read(r,VOCAB,D);
        }
        if (h.reply_rank) {
          if (h.reply_rank != rank) return SYM_FORMAT;
          read_english(r, rank, true);
        }
      }
    }
    return r.ok && r.offset == file.size ? SYM_OK : SYM_FORMAT;
  }

  std::string read(songyan::QuantScratch& q, const float* pcm, uint32_t samples, uint32_t beam,
                   bool tiled, bool compact, int* stop, uint32_t& english_windows,
                   RecordingRoute* route, Window window,
                   songyan::mobile::SpeechReview* review = nullptr,
                   songyan::mobile::aed::ReadAhead* ahead = nullptr) const {
    if (activity && songyan::mobile::aed::tone_only({pcm, samples})) {
      *stop = SYM_EOS;
      return {};
    }
    const bool can_split = window == Window::Full && samples >= 2*16000;
    songyan::mobile::Floats memory;
    uint32_t n = 0;
    using songyan::mobile::aed::SpeechPath;
    SpeechPath path_mode = SpeechPath::Mixed;
    bool english_take = false;
    const auto english_mode = songyan::mobile::aed::english_window(samples, window, compact);
    if (route && !route->choice.primary) {
      if (!route->router->gate.early && samples>=15*16000)
        n = encoder.run(q,pcm,samples,memory,tiled,path_mode,english_mode,interrupt,ahead,&english_take);
      auto candidate = route->try_read(q,memory.data(),n,offsets,pieces,pcm,samples,review);
      if (!candidate.empty() || route->status<0 || route->choice.restart()) {
        *stop = SYM_EOS;
        return candidate;
      }
    }
    if (!n) n = encoder.run(q,pcm,samples,memory,tiled,path_mode,english_mode,interrupt,ahead,&english_take);
    if (english_mode == songyan::mobile::aed::EnglishWindow::Standard &&
        (path_mode == SpeechPath::English || english_take)) ++english_windows;
    const bool quiet = activity && songyan::mobile::aed::inspect_activity(samples, window) &&
                       activity->logits(memory.data(),n)[0] < 0.f;
    if (quiet && window != Window::ShortRecording) {
      *stop = SYM_EOS;
      return {};
    }
    if (english && samples >= 15*16000 && english->accepts(q,memory.data(),n,offsets,pieces)) {
      auto words = english->decoder->recognize(pcm,samples,{});
      if (!words.text.empty()) {
        ++english_windows;
        *stop = SYM_EOS;
        if (review) review->source += words.text;
        return std::move(words.text);
      }
    }
    if (!tiled) q = {};
    if (ahead) ahead->decode();
    if (window == Window::Preview && recovery) {
      songyan::mobile::aed::CtcGuide guide(*recovery,q,memory.data(),n);
      std::string draft;
      guide.greedy(interrupt,[&](uint32_t id) {
        const std::string_view piece(pieces+offsets[id],offsets[id+1]-offsets[id]);
        // The vocabulary ends in language and dialect control labels.
        if (id > songyan::mobile::aed::EOS && !piece.empty() &&
            !(piece.front() == '<' && piece.back() == '>')) draft += piece;
        return false;
      });
      *stop = SYM_EOS;
      const auto start = draft.find_first_not_of(' ');
      if (start == std::string::npos) return {};
      return draft.substr(start,draft.find_last_not_of(' ') - start + 1);
    }
    const bool adapt = path_mode == SpeechPath::Mixed;
    const bool reply = path_mode == SpeechPath::EnglishReply;
    const bool use_english = reply || path_mode == SpeechPath::English;
    const auto& active = use_english ? *english_decoder :
                         adapt && mixed_decoder ? *mixed_decoder : decoder;
    songyan::mobile::aed::Decoder::FinalChoices alternatives;
    auto* choices = review ? &alternatives : nullptr;
    const bool check = recovery && can_split && !use_english &&
                       compact && beam==2 && !quiet && samples<=10*16000;
    auto path = compact
        ? active.run<songyan::SpeechQ4G32>(q,memory,n,beam,adapt,can_split,interrupt,choices,check,
                                         nullptr,reply ? reply_bias : nullptr)
        : active.run<songyan::Q8G32<64>>(q,memory,n,beam,adapt,can_split,interrupt,choices,false);
    auto han_only = [&](const auto& result) {
      songyan::mobile::aed::ScriptEvidence script;
      for (auto id : result.tokens)
        script.observe({pieces+offsets[id],offsets[id+1]-offsets[id]});
      return script.han && !script.latin;
    };
    if (check && path.done && !path.stalled && han_only(path)) {
      songyan::mobile::aed::CtcGuide guide(*recovery,q,memory.data(),n);
      if (guide.needs_retry(path.tokens.size(),interrupt)) {
        guide.prepare(interrupt);
        songyan::mobile::aed::Decoder::FinalChoices trial;
        auto longer = active.run<songyan::SpeechQ4G32>(
            q,memory,n,beam,adapt,can_split,interrupt,review ? &trial : nullptr,true,&guide);
        if (longer.done && !longer.stalled && longer.tokens.size()>path.tokens.size() && han_only(longer)) {
          path = std::move(longer);
          alternatives = std::move(trial);
        }
      }
    }
    if (check) songyan::mobile::Floats().swap(memory);
    // Later recordings can share the same mapping. A cancelled or silent
    // preview can exit before reading the decoder, so mark it warm only here.
    decoded.store(true, std::memory_order_relaxed);
    if (path.stalled || (path.tokens.empty() && samples > 10*16000 && can_split && !quiet)) {
      // Re-read only this window from the retained PCM. A forward-only reader
      // cannot seek, and the recording's language choice must not change.
      const uint32_t cut = songyan::mobile::quiet_cut(pcm,samples/2,std::min(samples/8,2u*16000));
      int first;
      auto text = read(q,pcm,cut,beam,tiled,compact,&first,english_windows,nullptr,Window::Split,review);
      auto tail = read(q,pcm+cut,samples-cut,beam,tiled,compact,stop,english_windows,nullptr,Window::Split,review);
      if (first != SYM_EOS) *stop = first;
      songyan::mobile::append_speech(text,tail);
      return text;
    }
    *stop = path.done ? SYM_EOS : SYM_TOKEN_BUDGET;
    // Short replies can carry little acoustic energy. Suppress a guess only
    // when the decoder also has low confidence, including the end token.
    if (quiet && path.done && path.logp < -std::log(2.f)*(path.tokens.size()+1)) return {};
    std::string result;
    const auto piece = [&](uint32_t id) {
      return std::string_view(pieces+offsets[id],offsets[id+1]-offsets[id]);
    };
    auto alt = path.alternatives.begin();
    for (size_t i=0; i<path.tokens.size(); ++i) {
      const auto label = piece(path.tokens[i]);
      while (review && alt!=path.alternatives.end() && alt->position==i) {
        review->offer(result.size(),label,piece(alt->word));
        ++alt;
      }
      result += label;
    }
    if (review) {
      for (const auto& tokens : alternatives) {
        std::string candidate;
        for (auto id : tokens) candidate += piece(id);
        review->offer_completed(result,candidate);
      }
      review->source += result;
    }
    const auto start = result.find_first_not_of(' ');
    if (start == std::string::npos) return {};
    return result.substr(start,result.find_last_not_of(' ')-start+1);
  }

  int transcribe(const float* pcm, sym_aed_reader reader, void* context, uint32_t samples,
                 uint32_t beam, uint32_t seconds, bool compact, char* dst, size_t capacity,
                 int* stop, uint32_t& english_windows, RecordingRoute* route=nullptr,
                 songyan::mobile::SpeechReview* review=nullptr,
                 songyan::mobile::aed::ReadAhead* ahead=nullptr, bool at_start=true) const try {
    // The last candidate cut can be at the window boundary. Inspect another
    // 40 ms for its energy without rereading it on the next call.
    songyan::mobile::Floats carry;
    songyan::QuantScratch q;
    if (reader) {
      using namespace songyan::mobile::aed;
      // Reuse the same scratch for unequal windows. Repeated growth at the
      // allocator's medium-block boundary retains pages in the extension.
      const auto frames = seconds*25;
      const auto width = std::max(TILE*INNER, frames*Frontend::WIDTH*Frontend::CHANNELS);
      q.q.reserve(width);
      q.pack.reserve(width);
      q.scales.reserve(frames);
    }
    std::string text;
    english_windows = 0;
    *stop = SYM_EOS;
    // A tail left by a silence cut is not a separate short recording.
    const auto span = at_start && samples < 2*16000 ? Window::ShortRecording : Window::Full;
    while (samples) {
      interrupt();
      songyan::mobile::Floats window;
      if (reader) {
        const uint32_t wanted = std::min(samples,seconds*16000+640);
        const auto kept = uint32_t(carry.size());
        window = std::move(carry);
        window.resize(wanted);
        if (wanted > kept && reader(context,window.data()+kept,wanted-kept)) return SYM_IO;
        pcm = window.data();
      }
      // Quiet cuts keep a full final window and limit both attention caches.
      const auto n = songyan::mobile::speech_window(pcm,samples,seconds);
      if (reader && n < window.size()) carry.assign(window.begin()+n,window.end());
      if (!std::all_of(pcm,pcm+n,[v=*pcm](float a){ return a == v; })) {
        int end;
        auto part = read(q,pcm,n,beam,reader!=nullptr,compact,&end,english_windows,route,span,review,ahead);
        // A different language later in the recording invalidates earlier
        // specialist results. No partial transcript has been committed yet.
        if (route && (route->status<0 || route->choice.restart())) return route->status;
        if (end != SYM_EOS) *stop = end;
        songyan::mobile::append_speech(text,part);
      }
      // Silence can bypass read() for the entire first span. Never apply
      // prefix frames at a later offset, even if the two peaks coincide.
      if (route) route->prefix.reset();
      if (!reader) pcm += n;
      samples -= n;
    }
    if (text.size() > capacity || text.size() > size_t(std::numeric_limits<int>::max())) return SYM_LIMIT;
    std::memcpy(dst,text.data(),text.size());
    return int(text.size());
  } catch (const songyan::mobile::SpeechInterrupt::Cancelled&) {
    return SYM_CANCELLED;
  }
};

extern "C" int sym_aed_open(const char* path, sym_aed** out) {
  if (!path || !out) return SYM_INVALID;
  *out = nullptr;
  try {
    auto model = std::make_unique<sym_aed>();
    int rc = model->load(path);
    if (rc) return rc;
    *out = model.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" void sym_aed_close(sym_aed* model) { delete model; }

extern "C" void sym_aed_set_cancel_check(sym_aed* model, sym_aed_cancelled check, void* context) {
  if (model) model->interrupt = {check,context};
}

extern "C" int sym_aed_attach_activity(sym_aed* model, const char* path) {
  if (!model || !path) return SYM_INVALID;
  try {
    auto activity = std::make_unique<songyan::mobile::aed::Activity>();
    const int rc = activity->open(path);
    if (rc) return rc;
    model->activity = std::move(activity);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_speech_router_open(const char* gate, const char* decoder,
                                      const char* encoder, sym_speech_router** out) {
  if (!gate || !decoder || !encoder || !out) return SYM_INVALID;
  *out = nullptr;
  try {
    auto r = std::make_unique<sym_speech_router>();
    int rc = r->gate.open(gate);
    if (!rc) rc = sym_dictation_open(decoder,encoder,&r->reader);
    if (rc) return rc;
    *out = r.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" void sym_speech_router_close(sym_speech_router* router) { delete router; }

static int transcribe_auto(const sym_aed* model, sym_speech_router* router,
                           const float* pcm, uint32_t samples, uint32_t beam,
                           char* text, size_t capacity, int* stop, int* language,
                           songyan::mobile::SpeechReview* review,
                           songyan::mobile::aed::ReadAhead* ahead=nullptr,
                           std::unique_ptr<songyan::mobile::dictation::Prefix> prefix={}) {
  if (!model || model->english || !router || !pcm || !text || !stop || !language ||
      !beam || beam>4 || samples<400) return SYM_INVALID;
  *language = SYM_DICTATION_OTHER;
  try {
    RecordingRoute route{router,model->interrupt,{},std::move(prefix)};
    uint32_t unused = 0;
    int rc = model->transcribe(pcm,nullptr,nullptr,samples,beam,35,false,
                                text,capacity,stop,unused,&route,review,ahead);
    if (rc < 0) return rc;
    if (route.choice.restart()) {
      if (review) *review = {};
      return model->transcribe(pcm,nullptr,nullptr,samples,beam,35,false,
                               text,capacity,stop,unused,nullptr,review,ahead);
    }
    *language = route.choice.language;
    return rc;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_aed_transcribe_auto(const sym_aed* model, sym_speech_router* router,
                                       const float* pcm, uint32_t samples, uint32_t beam,
                                       char* text, size_t capacity, int* stop, int* language) {
  return transcribe_auto(model,router,pcm,samples,beam,text,capacity,stop,language,nullptr);
}

extern "C" int sym_aed_attach_english(sym_aed* model, const char* path) {
  if (!model || !path) return SYM_INVALID;
  try {
    auto branch = std::make_unique<songyan::mobile::aed::English>();
    const int rc = branch->load(path);
    if (rc) return rc;
    model->english = std::move(branch);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_aed_transcribe(const sym_aed* model, const float* pcm, uint32_t samples,
                                  uint32_t beam, char* text, size_t capacity, int* stop) {
  return sym_aed_transcribe_windowed(model,pcm,samples,beam,35,text,capacity,stop);
}

extern "C" int sym_aed_transcribe_windowed(const sym_aed* model, const float* pcm, uint32_t samples,
                                           uint32_t beam, uint32_t seconds, char* text,
                                           size_t capacity, int* stop) {
  uint32_t english_windows;
  return sym_aed_transcribe_routed(model,pcm,samples,beam,seconds,text,capacity,stop,&english_windows);
}

extern "C" int sym_aed_transcribe_routed(const sym_aed* model, const float* pcm, uint32_t samples,
                                         uint32_t beam, uint32_t seconds, char* text,
                                         size_t capacity, int* stop, uint32_t* english_windows) {
  if (!model || !pcm || !text || !stop || !english_windows || !beam || beam > 4 || samples < 400 ||
      seconds < 6 || seconds > 35) return SYM_INVALID;
  try {
    return model->transcribe(pcm,nullptr,nullptr,samples,beam,seconds,false,
                             text,capacity,stop,*english_windows);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_aed_transcribe_reader(const sym_aed* model, sym_aed_reader reader, void* context,
                                         uint32_t samples, uint32_t beam, uint32_t seconds,
                                         uint32_t kv_bits, char* text, size_t capacity,
                                         int* stop, uint32_t* english_windows) {
  if (!model || !reader || !text || !stop || !english_windows || !beam || beam > 4 || samples < 400 ||
      seconds < 6 || seconds > 35 || (kv_bits != 4 && kv_bits != 8)) return SYM_INVALID;
  try {
    return model->transcribe(nullptr,reader,context,samples,beam,seconds,kv_bits==4,
                             text,capacity,stop,*english_windows);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

// Capture arrives in arbitrarily sized packets. Use the same PCM boundary for
// a short read, a full AudioRecord buffer and an AudioWorklet flush. Release
// completed blocks as soon as the decoder has consumed them.
struct sym_recording {
  static constexpr uint32_t hz = 16000, hop = hz / 100, limit = 60 * hz, block = 8192;
  const sym_aed* model;
  sym_speech_router* router;
  std::array<std::unique_ptr<int16_t[]>, (limit + block - 1) / block> blocks;
  uint32_t samples = 0;
  uint32_t offset = 0;
  const uint32_t window;
  const bool may_extend;  // Long English windows cost another 12 MiB.
  const uint32_t stride;
  const uint32_t first_check;
  uint32_t check;
  uint32_t pending_cut = 0;
  std::string transcript;
  std::optional<songyan::mobile::SpeechReview> review;
  bool finished = false;
  songyan::mobile::aed::ReadAhead ahead;

  // A draft advances independently of the real S cuts and M language decision.
  // Only the serial recording worker reads these fields.
  using Clock = std::chrono::steady_clock;
  Clock::time_point next_preview{};
  uint32_t preview_from = 0, last_preview = 0;
  std::string preview_prefix;
  std::unique_ptr<songyan::mobile::dictation::Prefix> prefix;
  Clock::time_point next_work{};

  static constexpr uint32_t preview_step = hz * 3 / 5;

  int idle() {
    if (!router) return prepare_pause();
    // Only the early long-form router must run the auxiliary encoder
    // regardless of language. Give captions and the final pass priority.
    if (!router->gate.early || samples <= 15*hz || samples > 35*hz) return 0;
    const auto start = Clock::now();
    // Captions wait for both enough new audio and the decoder cooldown.
    // A fast preview can finish well before the next packet deadline.
    if (start < next_work) return 0;
    constexpr auto margin = std::chrono::milliseconds(60);
    constexpr uint32_t reserve = hz * margin.count() / 1000;
    if (samples-last_preview >= preview_step-reserve && start+margin > next_preview) return 0;
    try {
      model->interrupt();
      if (!prefix) prefix = songyan::mobile::dictation::create_prefix(router->reader);
      if (prefix && !prefix->advance(samples,[this](uint32_t at,float* dst,uint32_t size) {
        copy_pcm(at,dst,size,false);
      })) {
        prefix->prefill(router->reader,[this](const float* x, uint32_t rows) {
          return songyan::mobile::dictation::mode_for_language(router->gate.early_language(x,rows));
        });
      }
      const auto end = Clock::now();
      next_work = end + (end-start);
      model->interrupt();
    } catch (const songyan::mobile::SpeechInterrupt::Cancelled&) {
      return SYM_CANCELLED;
    } catch (const std::bad_alloc&) {
      prefix.reset();
      next_work = Clock::time_point::max();
    }
    return 0;
  }

  sym_recording(const sym_aed* m, sym_speech_router* r, uint32_t seconds, bool extend)
      : model(m), router(r), window(seconds * hz), may_extend(extend), stride(window - (seconds / 4) * hz),
        first_check(window + (!r && seconds == 10 ? 240 : 300) * hop), check(first_check) {}

  void copy_pcm(uint32_t& cursor, float* dst, uint32_t count, bool consume) {
    while (count) {
      auto& buffer = blocks[cursor / block];
      const auto pos = cursor % block, n = std::min(block - pos, count);
      for (uint32_t i = 0; i < n; ++i) *dst++ = buffer[pos + i] / 32768.f;
      cursor += n;
      count -= n;
      if (consume && pos + n == block) buffer.reset();
    }
  }

  static int read(void* ptr, float* dst, uint32_t count) {
    auto& take = *static_cast<sym_recording*>(ptr);
    take.copy_pcm(take.offset, dst, count, true);
    return 0;
  }

  // If there is no pause, align the next search with the offline reader's
  // nominal group size so a late cut doesn't force an extra short group.
  uint32_t pause() const {
    const bool first = check == offset + first_check;
    const uint32_t base = check - first_check - (first ? 0 : window - stride);
    const uint32_t frames = window / hop;
    std::array<uint64_t, 1001> energy;
    energy[0] = 0;
    for (uint32_t t = 0, at = base; t < frames; ++t) {
      uint64_t sum = 0;
      for (uint32_t i = 0; i < hop; ++i, ++at) {
        const int32_t x = blocks[at / block][at % block];
        sum += uint32_t(x * x);
      }
      energy[t + 1] = energy[t] + sum;
    }
    if (!energy[frames]) return 0;
    // The central 60 ms of each 160 ms gap has double weight. Look for
    // 20 dB below the mean energy before considering a shallower gap.
    auto quiet = [&](uint32_t begin, uint32_t end, uint64_t ratio = 100) {
      uint64_t best = UINT64_MAX;
      uint32_t cut = 0;
      for (uint32_t t = begin; t <= end; ++t) {
        const auto value = (energy[t + 8] - energy[t - 8]) + (energy[t + 3] - energy[t - 3]);
        if (value < best) {
          best = value;
          cut = base + t * hop;
        }
      }
      return best * ratio * frames <= energy[frames] * 22 ? cut : 0u;
    };
    const auto begin = std::max(360u, frames - 320);
    const auto cut = quiet(begin, frames - (first ? 20 : 8));
    // Prefer the usual late boundary. On a ten-second take, an earlier pause
    // can spare eight more seconds of waiting for the next search.
    if (!cut && first && window == 10 * hz) {
      if (const auto earlier = quiet(360, begin - 1)) return earlier;
      // Continuous background noise can mask a pause. Accept a 12 dB
      // dip only when both sides have at least four seconds of context
      // at the original 12.4 s deadline.
      return quiet(480, 840, 16);
    }
    return cut;
  }

  struct Prepared {
    uint32_t end;
    std::string text;
    std::optional<songyan::mobile::SpeechReview> review;
    uint32_t english = 0;
  };
  std::unique_ptr<Prepared> prepared;

  // The words usually end a moment before the button is released. Read the whole take in that
  // silence, and keep the result for as long as nothing but silence follows it.
  std::unique_ptr<Prepared> spoken;
  uint64_t silence = 0;  // The most energy a silent frame of this take can have.
  Clock::time_point next_spoken{};
  float pace = 0;  // How long reading one second of audio takes on this device.
  static constexpr uint32_t frame = hz / 50;

  void measure(Clock::duration spent, uint32_t count) {
    pace = std::chrono::duration<float>(spent).count() * hz / count;
  }

  uint64_t energy(uint32_t from, uint32_t to) const {
    uint64_t sum = 0;
    while (from < to) {
      const auto* data = blocks[from / block].get() + from % block;
      const auto n = std::min(block - from % block, to - from);
      for (uint32_t i = 0; i < n; ++i) sum += uint32_t(int32_t(data[i]) * data[i]);
      from += n;
    }
    return sum;
  }

  // The last frame overlaps the one before it, or the silence already heard before `from`.
  bool silent(uint32_t from) const {
    for (; from + frame < samples; from += frame)
      if (energy(from, from + frame) > silence) return false;
    return from == samples || energy(samples - frame, samples) <= silence;
  }

  int prepare_spoken() {
    if (spoken) {
      if (silent(spoken->end)) return SYM_OK;
      spoken.reset();
    }
    const uint32_t count = samples - offset;
    const auto start = Clock::now();
    if (count < hz / 2 || start < next_spoken) return SYM_OK;
    // 25 dB below the average, which the pauses themselves already pull down.
    silence = energy(offset, samples) / count * frame / 316;
    // A breath between clauses is no reason to hold up the drafts with a long read.
    const auto gap = uint32_t(hz * std::clamp(pace * count / hz, .2f, .8f));
    if (!silence || gap >= count || !silent(samples - gap)) return SYM_OK;
    auto pending = std::make_unique<Prepared>();
    pending->end = samples;
    pending->review = review;
    // Every packet this read needs is here, so a release lets it finish.
    struct Clear {
      uint32_t& samples;
      ~Clear() { samples = 0; }
    } clear{required_samples};
    required_samples = samples;
    const int rc = recognize(samples, pending.get());
    const auto end = Clock::now();
    next_spoken = end + (end - start);
    measure(end - start, count);
    if (rc == SYM_OK) spoken = std::move(pending);
    return rc == SYM_CANCELLED ? rc : SYM_OK;
  }
  uint32_t attempted_check = 0;
  uint32_t required_samples = 0;
  bool english_long = false;
  static constexpr uint32_t english_max_window = 23 * hz;

  // Find the quietest 160 ms pause in [14 s, 19.8 s] from offset so long
  // English recordings (>23 s) split cleanly between clauses during capture.
  uint32_t english_pause() const {
    const uint32_t base = offset;
    constexpr uint32_t frames = 2000;  // 20 s at 100 Hz
    std::array<uint64_t, frames + 1> energy;
    energy[0] = 0;
    for (uint32_t t = 0, at = base; t < frames; ++t) {
      uint64_t sum = 0;
      for (uint32_t i = 0; i < hop; ++i, ++at) {
        const int32_t x = blocks[at / block][at % block];
        sum += uint32_t(x * x);
      }
      energy[t + 1] = energy[t] + sum;
    }
    uint64_t best = UINT64_MAX;
    uint32_t cut = base + 1700 * hop;
    for (uint32_t t = 1400; t <= 1980; ++t) {
      const auto value = (energy[t + 8] - energy[t - 8]) + (energy[t + 3] - energy[t - 3]);
      if (value < best) {
        best = value;
        cut = base + t * hop;
      }
    }
    return cut;
  }

  // By now the first ten seconds are immutable. Keep the official cut and
  // its minimum tail unchanged, even if the user releases during this read.
  int prepare_pause() {
    if (english_long || !may_extend || check != offset+first_check || attempted_check == check ||
        samples - offset < window) return 0;
    attempted_check = check;
    const auto cut = pause();
    if (!cut) return 0;
    try {
      auto pending = std::make_unique<Prepared>();
      pending->end = cut;
      pending->review = review;
      // The preview cancellation check runs synchronously on this worker.
      // After release only keep this read if the microphone has already
      // supplied every packet needed to confirm the original pause.
      struct Clear {
        uint32_t& samples;
        ~Clear() { samples = 0; }
      } clear{required_samples};
      required_samples = std::max(check,cut + 320*hop);
      const int rc = recognize(cut,pending.get());
      if (rc == SYM_CANCELLED) return rc;
      if (rc == SYM_OK) {
        if (offset == 0 && pending->english > 0) {
          // Defer cutting long English takes up to 35 s so the English
          // decoder keeps full-clause context; Mandarin/CSW stays on 10 s.
          english_long = true;
          pending_cut = 0;
          check = offset + english_max_window;
        } else {
          prepared = std::move(pending);
        }
      }
    } catch (const std::bad_alloc&) {
      // The original reader still owns every block.
    }
    return 0;
  }

  int recognize(uint32_t end, Prepared* pending, uint32_t* english_out = nullptr) {
    struct Peek { sym_recording* take; uint32_t at; } cursor{this,offset};
    const auto peek = +[](void* opaque, float* dst, uint32_t count) {
      auto& c = *static_cast<Peek*>(opaque);
      c.take->copy_pcm(c.at,dst,count,false);
      return 0;
    };
    auto& choices = pending ? pending->review : review;
    constexpr size_t capacity = 65535;
    auto text = std::make_unique_for_overwrite<char[]>(capacity);
    int stop = 0;
    uint32_t english = 0;
    const uint32_t win_sec = english_long ? english_max_window / hz : window / hz;
    const int n = model->transcribe(nullptr,pending ? peek : read,
                                    pending ? static_cast<void*>(&cursor) : this,end-offset,2,win_sec,true,
                                    text.get(),capacity,&stop,english,nullptr,choices ? &*choices : nullptr,&ahead,offset==0);
    if (n < 0) return n;
    if (stop != SYM_EOS) return SYM_LIMIT;
    if (pending) pending->english = english;
    if (english_out) *english_out = english;
    songyan::mobile::append_speech(pending ? pending->text : transcript,
                                    std::string_view(text.get(), size_t(n)));
    return SYM_OK;
  }

  int decode(uint32_t end) {
    if (spoken && end == samples && silent(spoken->end)) {
      try { model->interrupt(); }
      catch (const songyan::mobile::SpeechInterrupt::Cancelled&) { return SYM_CANCELLED; }
      offset = end;
      songyan::mobile::append_speech(transcript,spoken->text);
      review = std::move(spoken->review);
      spoken.reset();
      return SYM_OK;
    }
    spoken.reset();
    if (prepared && prepared->end == end && end < samples) {
      try { model->interrupt(); }
      catch (const songyan::mobile::SpeechInterrupt::Cancelled&) { return SYM_CANCELLED; }
      for (auto i = offset/block; i < end/block; ++i) blocks[i].reset();
      offset = end;
      songyan::mobile::append_speech(transcript,prepared->text);
      review = std::move(prepared->review);
      prepared.reset();
    } else if (!english_long && may_extend && offset == 0 && end < samples) {
      // Same English long-window hold when packets arrive without an idle
      // prepare_pause() pass (e.g., batch replay or busy UI thread).
      prepared.reset();
      auto probe = std::make_unique<Prepared>();
      probe->end = end;
      probe->review = review;
      const int rc = recognize(end, probe.get());
      if (rc != SYM_OK) return rc;
      if (probe->english > 0) {
        english_long = true;
        return SYM_OK;
      }
      for (auto i = offset/block; i < end/block; ++i) blocks[i].reset();
      offset = end;
      songyan::mobile::append_speech(transcript, probe->text);
      review = std::move(probe->review);
    } else {
      prepared.reset();
      const int rc = recognize(end,nullptr);
      if (rc != SYM_OK) return rc;
    }
    // A real cut supersedes all guesses about the consumed PCM.
    preview_from = offset;
    preview_prefix.clear();
    return SYM_OK;
  }
};

// Query only inside the synchronous preview cancellation callback.
extern "C" uint32_t sym_recording_required_samples(const sym_recording* take) {
  return take->required_samples;
}

extern "C" int sym_recording_open(const sym_aed* model, sym_speech_router* router,
                                   sym_recording** out) {
  if (!model || !out) return SYM_INVALID;
  *out = new (std::nothrow) sym_recording(model, router, 10, !router);
  return *out ? SYM_OK : SYM_MEMORY;
}

extern "C" int sym_recording_open_windowed(const sym_aed* model, uint32_t seconds,
                                            sym_recording** out) {
  if (!model || !out || seconds < 6 || seconds > 10) return SYM_INVALID;
  *out = new (std::nothrow) sym_recording(model, nullptr, seconds, false);
  return *out ? SYM_OK : SYM_MEMORY;
}

extern "C" void sym_recording_close(sym_recording* take) { delete take; }

extern "C" void sym_recording_enable_review(sym_recording* take) {
  if (take && !take->samples && !take->finished) take->review.emplace();
}

extern "C" int sym_recording_append(sym_recording* take, const uint8_t* pcm, size_t bytes) {
  if (!take || take->finished || (!pcm && bytes) || bytes % 2) return SYM_INVALID;
  if (bytes / 2 > sym_recording::limit - take->samples) return SYM_LIMIT;
  try {
    const bool first_packet = bytes && !take->samples;
    constexpr auto block = sym_recording::block;
    while (bytes) {
      const auto pos = take->samples % block;
      auto& buf = take->blocks[take->samples / block];
      if (!pos) buf = std::make_unique_for_overwrite<int16_t[]>(block);
      const auto n = std::min(block - pos, uint32_t(bytes / 2));
      std::memcpy(buf.get() + pos, pcm, 2 * n);
      take->samples += n;
      bytes -= 2 * n;
      pcm += 2 * n;
    }
    // A tap that never starts capture must not issue disk reads. The first
    // packet leaves almost the entire 600 ms preview interval to hide them.
    if (first_packet && !take->model->decoded.load(std::memory_order_relaxed)) {
      const auto& model = *take->model;
      take->ahead.start(model.file.data, model.decoder.embedding.data, model.decoder_end);
    }
    while (!take->router && take->samples >= take->check) {
      if (take->english_long) {
        const uint32_t cut = take->english_pause();
        const int rc = take->decode(cut);
        if (rc != SYM_OK) return rc;
        take->check = cut + sym_recording::english_max_window;
        continue;
      }
      const auto cut = take->pending_cut ? take->pending_cut : take->pause();
      if (cut) {
        // Keep 3.2 seconds for a release right after the cut. A late pause
        // can be known sooner, so remember it without rescanning each packet.
        const uint32_t ready = cut + 320 * sym_recording::hop;
        if (take->samples < ready) {
          take->pending_cut = cut;
          take->check = ready;
          break;
        }
        take->pending_cut = 0;
        const int rc = take->decode(cut);
        if (rc != SYM_OK) return rc;
        take->check = take->english_long ? take->offset + sym_recording::english_max_window
                                         : cut + take->first_check;
      } else {
        take->check += take->stride;
      }
    }
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_recording_preview(sym_recording* take, char* text, size_t capacity) {
  if (!take || !text) return SYM_INVALID;
  using Clock = sym_recording::Clock;
  constexpr auto hz = sym_recording::hz;
  constexpr uint32_t step = sym_recording::preview_step;
  const auto show = [&](const std::string& draft) -> int {
    std::string result = take->transcript;
    songyan::mobile::append_speech(result, draft);
    if (result.size() > capacity) return SYM_LIMIT;
    std::memcpy(text, result.data(), result.size());
    return int(result.size());
  };
  if (!take->router) {
    try {
      const bool known = take->spoken != nullptr;
      if (const int rc = take->prepare_spoken(); rc != SYM_OK) return rc;
      if (take->spoken) {
        // A draft of more silence would say the same.
        if (known) return take->idle();
        take->last_preview = take->preview_from = take->spoken->end;
        take->preview_prefix = take->spoken->text;
        return show(take->preview_prefix);
      }
    } catch (const std::bad_alloc&) { return SYM_MEMORY; }
  }
  if (take->samples - take->last_preview < step) return take->idle();
  const auto start = Clock::now();
  if (start < take->next_preview) return take->idle();
  take->last_preview = take->samples;
  try {
    // Skip stale audio when a slow decoder catches up with queued packets.
    // Never consume a block, advance the final reader, or run the M router.
    const auto from = std::max(take->preview_from, take->offset);
    uint32_t count = std::min(take->samples - from, 3 * hz);
    if (count < step) return 0;
    const uint32_t begin = take->samples - count;
    uint32_t cursor = begin;
    songyan::mobile::Floats pcm(count);
    take->copy_pcm(cursor, pcm.data(), count, false);
    const bool split = count >= 12 * hz / 5;
    if (split) count = songyan::mobile::quiet_cut(pcm.data(), count - hz / 5, hz * 3 / 20);
    std::string part;
    if (!std::all_of(pcm.begin(), pcm.begin() + count, [v=pcm[0]](float x) { return x == v; })) {
      take->model->interrupt();
      songyan::QuantScratch q;
      uint32_t english = 0;
      int stop = 0;
      part = take->model->read(q, pcm.data(), count, 1, true, true, &stop, english, nullptr,
                               sym_aed::Window::Preview, nullptr, &take->ahead);
      // Leave the microphone worker time to drain queued packets between
      // previews. A slower device naturally makes fewer guesses.
      const auto end = Clock::now();
      take->next_preview = end + (end - start);
      take->measure(end - start, count);
      take->model->interrupt();
      if (stop != SYM_EOS) return 0;
    }
    std::string draft = take->preview_prefix;
    songyan::mobile::append_speech(draft, part);
    if (split) {
      take->preview_prefix = draft;
      take->preview_from = begin + count;
    }
    return show(draft);
  } catch (const songyan::mobile::SpeechInterrupt::Cancelled&) {
    return SYM_CANCELLED;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_recording_finish(sym_recording* take, char* text, size_t capacity) {
  if (!take || take->finished || !text) return SYM_INVALID;
  // Two encoder frames. With one, the decoder has no room for a word and its end mark.
  if (take->samples < 1040) {
    take->finished = true;
    return 0;
  }
  try {
    if (take->router) {
      songyan::mobile::Floats pcm(take->samples);
      sym_recording::read(take, pcm.data(), take->samples);
      int stop = 0, language = 0;
      const int n = transcribe_auto(take->model,take->router,pcm.data(),take->samples,
                                    3,text,capacity,&stop,&language,take->review ? &*take->review : nullptr,
                                    &take->ahead,std::move(take->prefix));
      if (n < 0) return n;
      if (stop != SYM_EOS) return SYM_LIMIT;
      take->finished = true;
      return n;
    }
    const int rc = take->decode(take->samples);
    if (rc != SYM_OK) return rc;
    songyan::mobile::english_numbers::format(take->transcript, take->review ? &*take->review : nullptr);
    if (take->transcript.size() > capacity) return SYM_LIMIT;
    std::memcpy(text, take->transcript.data(), take->transcript.size());
    take->finished = true;
    return int(take->transcript.size());
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" int sym_recording_review(const sym_recording* take, const char* text, size_t length,
                                     char* json, size_t capacity) {
  if (!take || !take->finished || !text || !json) return SYM_INVALID;
  const std::string_view shown(text,length);
  if (length && !songyan::mobile::SpeechUtf8{}.accept(shown,true)) return SYM_INVALID;
  try {
    const auto result = take->review ? take->review->json(shown) : std::string("[]");
    if (result.size()>capacity || result.size()>size_t(std::numeric_limits<int>::max())) return SYM_LIMIT;
    std::memcpy(json,result.data(),result.size());
    return int(result.size());
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
