// English acoustic encoder and attention decoder adapted for Songyan.
// Cohere Labs, Cohere Transcribe 2.0 Nano (Apache-2.0).
// https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
#include "mobile_conformer.h"

namespace songyan::mobile::conformer {
namespace {
constexpr uint32_t D = 768, A = 1024, H = 128, VOCAB = 16384, LIMIT = 512;
constexpr float EPS = 2.44140625e-10f;

struct Rms {
  const float* w;
  uint32_t dim;

  void read(Reader& r, uint32_t d) {
    dim = d;
    w = r.take<float>(dim);
  }

  void apply(const float* x, float* dst, uint32_t count = 1) const {
    for (uint32_t i = 0; i < count; ++i)
      norm(x+i*dim, w, dst+i*dim, dim, EPS);
  }
};

template<uint32_t N>
struct Rotary {
  std::array<float, N/2> freq;

  Rotary() {
    for (uint32_t j = 0; j < N/2; ++j) freq[j] = std::pow(10000.f, -float(2*j)/N);
  }

  void fill(uint32_t n, float* cs, float* sn) const {
    for (uint32_t pos = 0; pos < n; ++pos) {
      for (uint32_t j = 0; j < N/2; ++j) {
        cs[pos*(N/2)+j] = std::cos(pos*freq[j]);
        sn[pos*(N/2)+j] = std::sin(pos*freq[j]);
      }
    }
  }

  static void apply(float* x, uint32_t n, const float* cs, const float* sn, const float* gain) {
    for (uint32_t i = 0; i < n; ++i, x += N) {
      norm(x, gain, x, N, EPS);
      for (uint32_t j = 0; j < N/2; ++j) {
        const float a = x[j], b = x[j+N/2];
        x[j] = cs[j]*a-sn[j]*b;
        x[j+N/2] = sn[j]*a+cs[j]*b;
      }
    }
  }

  void apply(float* x, uint32_t n, uint32_t pos, const float* gain) const {
    float cs[N/2], sn[N/2];
    for (uint32_t j = 0; j < N/2; ++j) {
      cs[j] = std::cos(pos*freq[j]);
      sn[j] = std::sin(pos*freq[j]);
    }
    apply(x, n, cs, sn, gain);
  }
};

struct AcousticFF {
  Rms rms;
  Linear gate, up, down;

  void read(Reader& r, uint32_t width) {
    rms.read(r, D);
    gate.read(r, width, D);
    up.read(r, width, D);
    down.read(r, D, width);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* tmp, float* scratch) const {
    const uint32_t width = gate.w.rows;
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      rms.apply(x+t*D, tmp, m);
      gate.apply(q, tmp, scratch, m);
      up.apply(q, tmp, scratch+m*width, m);
      swiglu(scratch, scratch+m*width, m*width);
      down.apply(q, scratch, tmp, m);
      add(x+t*D, tmp, .5f, m*D);
    }
  }
};

// A separate correction preserves the original quantization for short recordings.
struct SpeechDelta {
  static constexpr uint32_t rank = 12;
  QMatrix down, basis;

  void read(Reader& r, const QMatrix& weight) {
    down = r.matrix(rank, weight.cols, true);
    basis = r.matrix(rank, weight.rows, true);
  }

  void apply(QuantScratch& scratch, const float* input, float* output, uint32_t rows) const {
    float compressed[TILE*rank];
    scratch.multiply(down, input, compressed, rows);
    for (uint32_t k = 0; k < rank; ++k) {
      const auto* direction = reinterpret_cast<const int8_t*>(basis.data)+k*basis.cols;
      for (uint32_t t = 0; t < rows; ++t) {
        const float scale = compressed[t*rank+k]*basis.scales[k];
        auto* dst = output+t*basis.cols;
        for (uint32_t i = 0; i < basis.cols; ++i) dst[i] += scale*direction[i];
      }
    }
  }
};

struct LongAttention {
  SpeechDelta q, k, v, o;

  void read(Reader& r, const QMatrix& query, const QMatrix& key,
            const QMatrix& value, const QMatrix& output) {
    q.read(r, query);
    k.read(r, key);
    v.read(r, value);
    o.read(r, output);
  }
};

struct AcousticAttention {
  static constexpr uint32_t HEAD = D/8;
  Rms rms;
  const float *qn, *kn;
  QMatrix query, key, value;
  Linear output;
  LongAttention update;

  void read(Reader& r) {
    rms.read(r, D);
    qn = r.take<float>(HEAD);
    kn = r.take<float>(HEAD);
    query = r.matrix(D, D);
    key = r.matrix(D, D);
    value = r.matrix(D, D);
    output.read(r, D, D);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* kv, float* normed, float* tmp,
             float* work, float* context, const float* rope_cos, const float* rope_sin,
             bool long_form) const {
    constexpr uint32_t HALF = HEAD/2;
    const bool adapt = long_form && update.q.down.data;
    auto* v = kv+n*D;
    rms.apply(x, normed, n);
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      const auto* src = normed+t*D;
      q.multiply(key, src, kv+t*D, m);
      q.multiply(value, src, v+t*D, m);
      if (adapt) {
        update.k.apply(q, src, kv+t*D, m);
        update.v.apply(q, src, v+t*D, m);
      }
      for (uint32_t i = t; i < t+m; ++i)
        Rotary<HEAD>::apply(kv+i*D, 8, rope_cos+i*HALF, rope_sin+i*HALF, kn);
    }
    // Generate queries in tiles so SpeechDelta stays within TILE*rank and quantization matches baseline.
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      const auto* src = normed+t*D;
      q.multiply(query, src, work, m);
      if (adapt) update.q.apply(q, src, work, m);
      for (uint32_t i = 0; i < m; ++i)
        Rotary<HEAD>::apply(work+i*D, 8, rope_cos+(t+i)*HALF, rope_sin+(t+i)*HALF, qn);
      encoder_self_attention(work, kv, v, context, n, m);
      output.apply(q, context, tmp, m);
      if (adapt) update.o.apply(q, context, tmp, m);
      add(x+t*D, tmp, 1.f, m*D);
    }
  }
};

struct AcousticLayer {
  AcousticFF first, last;
  AcousticAttention attention;
  Convolution<D, Rms> conv;

  void read(Reader& r, uint32_t width) {
    first.read(r, width);
    attention.read(r);
    const auto bits = r.bits;
    r.bits = 8;
    conv.read(r);
    r.bits = bits;
    last.read(r, width);
  }
};

// Adapt the multilingual frames to the residual stream of the retained encoder.
struct SpeechBridge {
  static constexpr uint32_t IN = 512, W = 320, HEAD = W/4;

  struct Projection {
    features::Normalization normalize;
    QMatrix weight;

    void read(Reader& r, uint32_t output, uint32_t input) {
      normalize.read(r, input);
      weight = r.matrix(output, input);
    }

    void apply(QuantScratch& q, const float* src, uint32_t n, float* tmp, float* out) const {
      normalize.apply(src, tmp, n);
      q.multiply(weight, tmp, out, n);
    }
  };

  struct Block {
    features::Normalization local, feed;
    const float *kernel, *bias;
    Projection queries;
    QMatrix output;
    Linear up, down;

    void read(Reader& r) {
      local.read(r, W);
      kernel = r.take<float>(7*W);
      bias = r.take<float>(W);
      queries.read(r, 3*W, W);
      output = r.matrix(W, W);
      feed.read(r, W);
      up.read(r, 3*W, W);
      down.read(r, W, 3*W);
    }

    void apply(QuantScratch& q, float* x, uint32_t n, float* rows, float* qkv,
               float* tmp) const {
      local.apply(x, rows, n);
      for (uint32_t t = 0; t < n; ++t) {
        auto* y = x+t*W;
        add(y, bias, 1.f, W);
        for (uint32_t j = 0; j < 7; ++j) {
          if (t+j < 3 || t+j-3 >= n) continue;
          const auto* row = rows+(t+j-3)*W;
          for (uint32_t k = 0; k < W; ++k) y[k] += row[k]*kernel[j*W+k];
        }
      }
      for (uint32_t t = 0; t < n; t += TILE)
        queries.apply(q, x+t*W, std::min(TILE, n-t), tmp, qkv+t*3*W);
      bridge_self_attention(qkv, rows, n);
      for (uint32_t t = 0; t < n; t += TILE) {
        const uint32_t m = std::min(TILE, n-t);
        auto* y = x+t*W;
        q.multiply(output, rows+t*W, tmp, m);
        add(y, tmp, 1.f, m*W);
        feed.apply(y, tmp, m);
        up.apply(q, tmp, qkv, m);
        for (uint32_t k = 0; k < 3*m*W; ++k) qkv[k] = silu(qkv[k]);
        down.apply(q, qkv, tmp, m);
        add(y, tmp, 1.f, m*W);
      }
    }
  };

  std::array<Projection, 4> taps;
  std::array<Block, 4> body;
  Projection refine;
  const float *gain, *center;

  void read(Reader& r) {
    for (auto& projection : taps) projection.read(r, W, IN);
    for (auto& block : body) block.read(r);
    refine.read(r, D, W);
    gain = r.take<float>(D);
    center = r.take<float>(D);
  }

  Floats run(QuantScratch& q, const SpeechViews& source, uint32_t samples) const {
    const uint32_t frames = 1+(samples-400)/960, n = (samples/160+7)/8;
    Floats tmp(TILE*IN), rows(std::max(frames, n)*W), qkv(3*std::max(n, TILE)*W);
    for (size_t i = 0; i < taps.size(); ++i) {
      if (source[i].size() != frames*IN) return {};
      for (uint32_t t = 0; t < frames; t += TILE) {
        const auto m = std::min(TILE, frames-t);
        taps[i].apply(q, source[i].data()+t*IN, m, tmp.data(), qkv.data());
        add(rows.data()+t*W, qkv.data(), .5f, m*W);
      }
    }
    // The first 60 ms and 80 ms frames share an origin. Clamp only at the trailing edge.
    Floats x(n*W);
    for (uint32_t t = 0; t < n; ++t) {
      const auto left = std::min(4*t/3, frames-1), right = std::min(left+1, frames-1);
      const float alpha = float(4*t%3)/3.f;
      for (uint32_t j = 0; j < W; ++j) {
        const float a = rows[left*W+j], b = rows[right*W+j];
        x[t*W+j] = a + alpha*(b-a);
      }
    }
    for (const auto& block : body)
      block.apply(q, x.data(), n, rows.data(), qkv.data(), tmp.data());
    Floats encoded(n*D);
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      refine.apply(q, x.data()+t*W, m, tmp.data(), encoded.data()+t*D);
      for (uint32_t i = t; i < t+m; ++i) {
        auto* row = encoded.data()+i*D;
        norm(row, gain, row, D, 1.e-6f);
        add(row, center, 1.f, D);
      }
    }
    return encoded;
  }
};

struct SpeechEncoder {
  std::unique_ptr<SpeechBridge> bridge;
  Frontend<128, D, true> front;
  std::vector<AcousticLayer> layers;
  Rms end;
  QMatrix project;

  void read(Reader& r, uint32_t depth, uint32_t width, bool shared) {
    const auto bits = r.bits;
    r.bits = 8;
    if (shared) {
      bridge = std::make_unique<SpeechBridge>();
      bridge->read(r);
    } else {
      front.read(r);
    }
    r.bits = bits;
    layers.resize(depth);
    for (auto& layer : layers) layer.read(r, width);
    end.read(r, D);
    project = r.matrix(A, D);
  }

  std::vector<Floats> run(QuantScratch& q, const float* pcm, uint32_t samples,
                          const SpeechReader& read, bool long_form) const {
    auto x = bridge ? bridge->run(q, read(pcm, samples), samples) : front.encode(pcm, samples, q, false);
    if (x.empty()) return {};
    const uint32_t n = uint32_t(x.size()/D);
    Floats tmp(TILE*D);
    // Retire attention buffers before materializing the decoder's memory.
    {
      constexpr uint32_t HALF = AcousticAttention::HEAD/2;
      Floats kv(2*n*D), normed(n*D), context(TILE*D), rope_cos(n*HALF), rope_sin(n*HALF);
      encoder_rotary_tables(n, rope_cos.data(), rope_sin.data());
      const uint32_t width = layers.front().first.gate.w.rows;
      Floats work(2*TILE*std::max(width, D));
      for (const auto& layer : layers) {
        layer.first.apply(q, x.data(), n, tmp.data(), work.data());
        layer.attention.apply(q, x.data(), n, kv.data(), normed.data(), tmp.data(), work.data(),
                              context.data(), rope_cos.data(), rope_sin.data(), long_form);
        layer.conv.apply(q, x.data(), n, kv.data(), tmp.data(), work.data());
        layer.last.apply(q, x.data(), n, tmp.data(), work.data());
      }
    }
    // Each block can be returned to the OS as soon as every decoder layer
    // has projected it. Keep the original tile boundaries for quantization.
    constexpr uint32_t block = 4*TILE;
    std::vector<Floats> memory;
    for (uint32_t t = 0; t < n; t += TILE) {
      if (t%block == 0) memory.emplace_back(std::min(block, n-t)*A);
      const auto m = std::min(TILE, n-t);
      end.apply(x.data()+t*D, tmp.data(), m);
      q.multiply(project, tmp.data(), memory.back().data()+(t%block)*A, m);
    }
    return memory;
  }
};


// Values for the speech memory and the causal decoder share the keyboard's Q8G32 format.
struct DecoderAttention {
  Rms rms;
  const float *qn, *kn;
  QMatrix query, key, value, output;
  LongAttention update;

  void read(Reader& r, uint32_t heads) {
    rms.read(r, A);
    qn = r.take<float>(H);
    kn = r.take<float>(H);
    query = r.matrix(A, A);
    key = r.matrix(heads*H, A);
    value = r.matrix(heads*H, A);
    output = r.matrix(A, A);
  }

  void project(QuantScratch& q, const float* src, PackedKV<H>* kv, uint32_t n, bool long_form) const {
    Floats keys(TILE*A), values(TILE*A);
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      q.multiply(key, src+t*A, keys.data(), m);
      q.multiply(value, src+t*A, values.data(), m);
      if (long_form) {
        update.k.apply(q, src+t*A, keys.data(), m);
        update.v.apply(q, src+t*A, values.data(), m);
      }
      for (uint32_t i = 0; i < m*8; ++i) {
        auto* k = keys.data()+i*H;
        norm(k, kn, k, H, EPS);
        kv[t*8+i].key.store(k);
        kv[t*8+i].value.store(values.data()+i*H);
      }
    }
  }

  void step(QuantScratch& q, float* x, PackedKV<H>* kv, uint32_t n, bool self, bool long_form) const {
    static const Rotary<H> rope;
    const uint32_t heads = self ? 4 : 8;
    float in[A], queries[A], context[A]{}, scores[LIMIT];
    rms.apply(x, in);
    q.multiply(query, in, queries);
    if (long_form) update.q.apply(q, in, queries, 1);
    if (self) {
      float k[4*H], v[4*H];
      q.multiply(key, in, k);
      q.multiply(value, in, v);
      if (long_form) {
        update.k.apply(q, in, k, 1);
        update.v.apply(q, in, v, 1);
      }
      rope.apply(k, 4, n-1, kn);
      rope.apply(queries, 8, n-1, qn);
      for (uint32_t i = 0; i < 4; ++i) {
        kv[(n-1)*4+i].key.store(k+i*H);
        kv[(n-1)*4+i].value.store(v+i*H);
      }
    } else {
      for (uint32_t i = 0; i < 8; ++i)
        norm(queries+i*H, qn, queries+i*H, H, EPS);
    }
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t which = i*heads/8;
      const songyan::QuantQuery<H> row(queries+i*H);
      for (uint32_t j = 0; j < n; ++j)
        scores[j] = kv[j*heads+which].key.dot(row)/std::sqrt(float(H));
      softmax(scores, n);
      for (uint32_t j = 0; j < n; ++j)
        kv[j*heads+which].value.accumulate(context+i*H, scores[j]);
    }
    q.multiply(output, context, in);
    if (long_form) update.o.apply(q, context, in, 1);
    add(x, in, 1.f, A);
  }
};

struct ReaderLayer {
  static constexpr uint32_t INNER = 3072;
  DecoderAttention self, cross;
  Rms rms;
  QMatrix gate, up, down;

  void read(Reader& r) {
    self.read(r, 4);
    cross.read(r, 8);
    rms.read(r, A);
    gate = r.matrix(INNER, A);
    up = r.matrix(INNER, A);
    down = r.matrix(A, INNER);
  }

  void step(QuantScratch& q, float* x, PackedKV<H>* cache, uint32_t position,
            PackedKV<H>* audio, uint32_t n, bool long_form) const {
    self.step(q, x, cache, position+1, true, long_form);
    cross.step(q, x, audio, n, false, long_form);
    float tmp[A], left[INNER], right[INNER];
    rms.apply(x, tmp);
    q.multiply(gate, tmp, left);
    q.multiply(up, tmp, right);
    swiglu(left, right, INNER);
    q.multiply(down, left, tmp);
    add(x, tmp, 1.f, A);
  }
};

struct Transcription final : Decoder {
  SpeechEncoder encoder;
  const uint32_t *prompt, *offsets;
  const char* pieces = nullptr;
  const uint16_t* paths = nullptr;
  uint32_t classes = VOCAB;
  QMatrix embedding;
  std::array<ReaderLayer, 4> layers;
  Rms end;
  bool with_update = false;

  bool read(Reader& r, const Header& h) {
    if (h.enc_dim != D || h.enc_layers == 0 || h.enc_layers > 24 ||
        !(h.bits == 4 || h.bits == 8)) return false;
    const bool direct = h.version == 6;
    const bool standalone = std::memcmp(h.magic, "SYAE", 4) == 0;
    const bool compact = direct || standalone;
    const auto* layout = r.take<uint32_t>(compact ? 8 : 7);
    if (!r.ok || !layout[0] || layout[0] % 32 || layout[0] > 2304) return false;
    if (compact) {
      classes = layout[7];
      if (classes <= 3 || classes > VOCAB) return false;
    }
    prompt = layout+1;
    for (uint32_t i = 0; i < 6; ++i) if (prompt[i] >= classes) return false;
    const uint32_t entries = direct ? classes*2 : classes;
    offsets = r.take<uint32_t>(entries+1);
    if (!r.ok || offsets[0] || !std::is_sorted(offsets, offsets+entries+1) ||
        offsets[entries] > entries*64) return false;
    if (direct) {
      paths = r.take<uint16_t>(offsets[entries]);
      if (!r.ok || !std::all_of(paths, paths+offsets[entries],
                                [](uint16_t t) { return t >= 32 && t < 22088; })) return false;
    } else {
      pieces = r.take<char>(offsets[entries]);
    }
    encoder.read(r, h.enc_layers, layout[0], h.version == 4);
    embedding = r.matrix(classes, A, true);
    for (auto& layer : layers) layer.read(r);
    end.read(r, A);
    if (h.version == 5 || compact) {
      if (encoder.layers.size() != 24) return false;
      for (size_t i = 12; i < encoder.layers.size(); ++i) {
        auto& a = encoder.layers[i].attention;
        a.update.read(r, a.query, a.key, a.value, a.output.w);
      }
      for (auto& layer : layers) {
        for (auto* a : {&layer.self, &layer.cross})
          a->update.read(r, a->query, a->key, a->value, a->output);
      }
      with_update = true;
    }
    return r.ok;
  }

  SpeechResult window(const float* pcm, uint32_t samples, const SpeechReader& read, bool long_form) const {
    QuantScratch q;
    const uint32_t n = (samples/160+7)/8;
    KVPages<H> audio(layers.size()*8*n);
    {
      auto memory = encoder.run(q, pcm, samples, read, long_form);
      if (memory.empty()) return {};
      uint32_t first = 0;
      for (auto& block : memory) {
        const uint32_t count = uint32_t(block.size()/A);
        for (size_t i = 0; i < layers.size(); ++i)
          layers[i].cross.project(q, block.data(), audio.data()+(i*n+first)*8, count, long_form);
        first += count;
        Floats().swap(block);
      }
    }
    KVPages<H> cache(layers.size()*4*LIMIT);
    Floats logits(classes);
    SpeechResult output;
    uint32_t token = 0;
    for (uint32_t t = 0; t < LIMIT-1; ++t) {
      if (t < 6) token = prompt[t];
      const auto* weights = reinterpret_cast<const int8_t*>(embedding.data)+token*A;
      float x[A];
      for (uint32_t i = 0; i < A; ++i) x[i] = weights[i]*embedding.scales[token];
      for (size_t i = 0; i < layers.size(); ++i)
        layers[i].step(q, x, cache.data()+i*4*LIMIT, t, audio.data()+i*n*8, n, long_form);
      if (t < 5) continue;
      end.apply(x, x);
      q.multiply(embedding, x, logits.data());
      token = uint32_t(std::max_element(logits.begin(), logits.end())-logits.begin());
      if (token == 3) {
        if (paths) {
          while (!output.ids.empty() && output.ids.back() == 32 + ' ') output.ids.pop_back();
        } else {
          auto& text = output.text;
          const auto start = text.find_first_not_of(' ');
          if (start == std::string::npos) return {};
          text = text.substr(start, text.find_last_not_of(' ')-start+1);
        }
        return output;
      }
      if (paths) {
        const uint32_t row = 2*token + output.ids.empty();
        output.ids.insert(output.ids.end(), paths+offsets[row], paths+offsets[row+1]);
      } else {
        output.text.append(pieces+offsets[token], offsets[token+1]-offsets[token]);
      }
    }
    return {};
  }

  SpeechResult recognize(const float* pcm, uint32_t samples, const SpeechReader& read) const override {
    constexpr uint32_t maximum = 35*16000;
    if (samples < 400) return {};
    // All windows of one recording use the same attention weights.
    const bool long_form = with_update && samples >= 15u*16000;
    SpeechResult answer;
    while (samples > maximum) {
      const auto cut = speech_window(pcm, samples);
      auto part = window(pcm, cut, read, long_form);
      if (part.empty()) return {};
      answer.join(part);
      samples -= cut;
      pcm += cut;
    }
    auto last = window(pcm, samples, read, long_form);
    if (last.empty()) return {};
    if (answer.empty()) return last;
    answer.join(last);
    return answer;
  }
};
}  // namespace

void encoder_rotary_tables(uint32_t n, float* rope_cos, float* rope_sin) {
  static const Rotary<AcousticAttention::HEAD> rope;
  rope.fill(n, rope_cos, rope_sin);
}

void encoder_rotary_apply(float* x, uint32_t count, const float* cs, const float* sn, const float* gain) {
  Rotary<AcousticAttention::HEAD>::apply(x, count, cs, sn, gain);
}

void encoder_self_attention(const float* queries, const float* keys, const float* values,
                            float* context, uint32_t n, uint32_t m) {
  if (n == 0 || m == 0) return;
  constexpr uint32_t HEAD = AcousticAttention::HEAD;
  constexpr uint32_t HEADS = D/HEAD;
  const float denom = std::sqrt(float(HEAD));
  parallel_chunks(HEADS*m, 8, [&](uint32_t first, uint32_t end) {
    float stack_scores[LIMIT];
    Floats heap_scores;
    float* scores = stack_scores;
    if (n > LIMIT) {
      heap_scores.resize(n);
      scores = heap_scores.data();
    }
    for (uint32_t idx = first; idx < end; ++idx) {
      const uint32_t head = idx / m;
      const uint32_t i = idx % m;
      const uint32_t h = head * HEAD;
      const float* qrow = queries + i*D + h;
      float* out = context + i*D + h;
      std::fill_n(out, HEAD, 0.f);
      for (uint32_t j = 0; j < n; ++j)
        scores[j] = dot(qrow, keys + j*D + h, HEAD) / denom;
      softmax(scores, n);
      for (uint32_t j = 0; j < n; ++j)
        add(out, values + j*D + h, scores[j], HEAD);
    }
  });
}

void bridge_self_attention(const float* qkv, float* rows, uint32_t n) {
  if (n == 0) return;
  constexpr uint32_t W = SpeechBridge::W;
  constexpr uint32_t HEAD = SpeechBridge::HEAD;
  constexpr uint32_t HEADS = W/HEAD;
  const float denom = std::sqrt(float(HEAD));
  parallel_chunks(HEADS*n, 16, [&](uint32_t first, uint32_t end) {
    float stack_scores[LIMIT];
    Floats heap_scores;
    float* scores = stack_scores;
    if (n > LIMIT) {
      heap_scores.resize(n);
      scores = heap_scores.data();
    }
    for (uint32_t idx = first; idx < end; ++idx) {
      const uint32_t head = idx / n;
      const uint32_t t = idx % n;
      const uint32_t h = head * HEAD;
      const float* qrow = qkv + t*3*W + h;
      float* out = rows + t*W + h;
      std::fill_n(out, HEAD, 0.f);
      for (uint32_t j = 0; j < n; ++j)
        scores[j] = dot(qrow, qkv + j*3*W + W + h, HEAD) / denom;
      softmax(scores, n);
      for (uint32_t j = 0; j < n; ++j)
        add(out, qkv + j*3*W + 2*W + h, scores[j], HEAD);
    }
  });
}

std::unique_ptr<Decoder> read_transcription(Reader& r, const Header& h) {
  auto model = std::make_unique<Transcription>();
  if (!model->read(r, h)) return {};
  return model;
}

}  // namespace songyan::mobile::conformer
