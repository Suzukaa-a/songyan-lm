// NVIDIA FastConformer and Parakeet, optional inference for voiced English.
// https://huggingface.co/nvidia/parakeet-tdt_ctc-110m (CC BY 4.0)
// https://huggingface.co/nvidia/stt_en_fastconformer_ctc_large (CC BY 4.0)
#include "mobile_conformer.h"
#include "mobile_internal.h"

namespace songyan::mobile {
namespace {

using features::Linear;
using features::Normalization;
using conformer::silu;
using conformer::TILE;
constexpr uint32_t D = 512, H = 64, F = 2048, WORDS = 1024;

struct Gate {
  static constexpr uint32_t R = features::GateFrames::R;
  features::GateFrames stem;
  const float *local, *offset, *mix, *mid, *up, *end;
  uint32_t minimum = 0;
  float threshold = 0;

  bool read(Reader& r) {
    const auto* h = r.take<float>(2);
    if (!r.ok) return false;
    threshold = h[0];
    std::memcpy(&minimum, h+1, 4);
    if (!std::isfinite(threshold) || minimum < 400 || minimum > 35*16000) return false;
    stem.read(r);
    local = r.take<float>(R);
    offset = r.take<float>(1);
    mix = r.take<float>(R*2*R);
    mid = r.take<float>(R);
    up = r.take<float>(R);
    end = r.take<float>(1);
    return r.ok;
  }

  EnglishDecision classify(const float* x, uint32_t n, bool brief) const {
    if (n <= 4) return {};
    const bool enough = n-4 >= 1+(minimum-400)/960;
    if (!enough && !brief) return {};
    const uint32_t size = n-4;
    float pair[2*R]{};
    Floats frames(size*R);
    stem.project(x, size, pair, frames.data());
    for (uint32_t t = 0; t < size; ++t) add(pair+R, frames.data()+t*R, 1.f, R);
    for (uint32_t j = 0; j < R; ++j) pair[R+j] /= size;
    float score = *end;
    for (uint32_t j = 0; j < R; ++j)
      score += up[j]*silu(dot(pair, mix+j*2*R, 2*R)+mid[j]);
    float low = -INFINITY;
    for (uint32_t t = 0; t < size; ++t) {
      float row[R];
      stem.local(frames.data(), size, t, row);
      low = ctc::logadd(low, -(dot(row, local, R)+*offset));
    }
    // A probable English fragment can keep the multilingual scales even
    // when there is too little evidence to use the English-only decoder.
    const float margin = score + std::log(float(size)) - low;
    return {enough && margin > threshold, margin > 0.f};
  }
};

struct FeedForward {
  Normalization norm;
  Linear up, down;

  void read(Reader& r) {
    norm.read(r, D);
    up.read(r, F, D);
    down.read(r, D, F);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, float* tmp, float* ff) const {
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      norm.apply(x+t*D, tmp, m);
      up.apply(q, tmp, ff, m);
      for (uint32_t j = 0; j < m*F; ++j) ff[j] = silu(ff[j]);
      down.apply(q, ff, tmp, m);
      add(x+t*D, tmp, .5f, m*D);
    }
  }
};

struct Attention {
  Normalization norm;
  Linear qkv, output;
  QMatrix position;
  const float *u, *v;

  void read(Reader& r) {
    norm.read(r, D);
    qkv.read(r, 3*D, D);
    position = r.matrix(D, D);
    u = r.take<float>(D);
    v = r.take<float>(D);
    output.read(r, D, D);
  }

  void apply(QuantScratch& q, float* x, uint32_t n, const float* offsets, float* triples,
             float* relative, float* hidden, float* tmp, float* probabilities) const {
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      norm.apply(x+t*D, tmp, m);
      qkv.apply(q, tmp, triples+3*t*D, m);
    }
    for (uint32_t t = 0; t < 2*n-1; t += TILE) {
      auto m = std::min(TILE, 2*n-1-t);
      q.multiply(position, offsets+t*D, relative+t*D, m);
    }
    for (uint32_t t = 0; t < n; t += TILE) {
      const auto m = std::min(TILE, n-t);
      std::fill_n(hidden, m*D, 0.f);
      for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t h = 0; h < D; h += H) {
          const auto* query = triples+3*(t+i)*D+h;
          float content[H], bias[H];
          for (uint32_t k = 0; k < H; ++k) {
            content[k] = query[k]+u[h+k];
            bias[k] = query[k]+v[h+k];
          }
          for (uint32_t j = 0; j < n; ++j) {
            const auto* key = triples+3*j*D+D+h;
            const auto* delta = relative+(n-1-(t+i)+j)*D+h;
            probabilities[j] = (dot(content, key, H)+dot(bias, delta, H))*.125f;
          }
          softmax(probabilities, n);
          for (uint32_t j = 0; j < n; ++j)
            add(hidden+i*D+h, triples+3*j*D+2*D+h, probabilities[j], H);
        }
      }
      output.apply(q, hidden, tmp, m);
      add(x+t*D, tmp, 1.f, m*D);
    }
  }
};

struct Layer {
  FeedForward first, second;
  Attention attention;
  conformer::Convolution<D, Normalization> conv;
  Normalization out;
  void read(Reader& r) {
    first.read(r);
    attention.read(r);
    conv.read(r);
    second.read(r);
    out.read(r, D);
  }
};

struct DurationDecoder {
  static constexpr uint32_t K = 640, DURATIONS = 5;
  QMatrix inputs;
  Linear recurrent, prediction, acoustic, joint;

  void read(Reader& r) {
    inputs = r.matrix(WORDS+1, 4*K);
    recurrent.read(r, 4*K, K);
    prediction.read(r, K, K);
    acoustic.read(r, K, D);
    joint.read(r, WORDS+1+DURATIONS, K);
  }

  struct Predictor {
    Floats memory = Floats(8*K);
    bool started = false;
    uint32_t remaining = 0;
  };

  bool run(QuantScratch& q, const float* x, uint32_t n, const char* pieces,
           const uint32_t* index, Predictor& state, std::string& text) const {
    Floats scores(WORDS+1+DURATIONS), frames(n*K);
    float* hidden = state.memory.data();
    float* cell = hidden+K;
    float* projected = cell+K;
    float* mix = projected+K;
    float* gates = mix+K;
    auto predict = [&](uint32_t id) {
      recurrent.apply(q, hidden, gates, 1);
      const auto* src = reinterpret_cast<const int8_t*>(inputs.data)+id*4*K;
      for (uint32_t j = 0; j < 4*K; ++j) gates[j] += inputs.scales[id]*src[j];
      auto sigmoid = [](float z) { return 1.f/(1.f+std::exp(-z)); };
      for (uint32_t j = 0; j < K; ++j) {
        cell[j] = sigmoid(gates[K+j])*cell[j] + sigmoid(gates[j])*std::tanh(gates[2*K+j]);
        hidden[j] = sigmoid(gates[3*K+j])*std::tanh(cell[j]);
      }
      prediction.apply(q, hidden, projected, 1);
    };
    for (uint32_t t = 0; t < n; t += TILE)
      acoustic.apply(q, x+t*D, frames.data()+t*K, std::min(n-t, TILE));
    // One blank starts the predictor. Later blanks only move the acoustic clock.
    if (!state.started) {
      predict(WORDS);
      state.started = true;
    }
    uint32_t at = state.remaining, emissions = 0;
    const auto* row = scores.data();
    const auto* duration = row+WORDS+1;
    while (at < n) {
      for (uint32_t j = 0; j < K; ++j) mix[j] = std::max(0.f, frames[at*K+j]+projected[j]);
      joint.apply(q, mix, scores.data(), 1);
      const auto id = uint32_t(std::max_element(row, duration)-row);
      auto advance = uint32_t(std::max_element(duration, duration+DURATIONS)-duration);
      if (id == WORDS) {
        advance = std::max(1u, advance);
      } else {
        if (!id || ++emissions > 10) return false;
        text.append(pieces+index[id], index[id+1]-index[id]);
        predict(id);
      }
      if (advance) emissions = 0;
      at += advance;
    }
    // Token duration can skip frames on the other side of a window boundary.
    state.remaining = at-n;
    return true;
  }
};

struct FastConformer final : conformer::Decoder {
  conformer::Frontend<80, D, false> front;
  std::vector<Layer> layers;
  Linear head;
  std::unique_ptr<DurationDecoder> durations;
  const uint32_t* index;
  const char* pieces;

  int load(Reader& r, const Header& h) {
    if (!((h.version == 1 && h.enc_layers == 18) || (h.version == 2 && h.enc_layers == 17)) ||
        h.bits != 8 || h.enc_dim != D) return SYM_FORMAT;
    index = r.take<uint32_t>(WORDS+1);
    if (!r.ok || index[0] || !std::is_sorted(index, index+WORDS+1) || index[WORDS] > WORDS*64)
      return SYM_FORMAT;
    pieces = r.take<char>(index[WORDS]);
    front.read(r);
    layers.resize(h.enc_layers);
    for (auto& layer : layers) layer.read(r);
    if (h.version == 2) {
      durations = std::make_unique<DurationDecoder>();
      durations->read(r);
    } else {
      head.read(r, WORDS+1, D);
    }
    return r.ok ? SYM_OK : SYM_FORMAT;
  }

  Floats encode(QuantScratch& q, const float* pcm, uint32_t samples) const {
    Floats x = front.encode(pcm, samples, q, !durations);
    const uint32_t n = uint32_t(x.size()/D);
    Floats offsets((2*n-1)*D), relative(offsets.size()), projection(n*3*D);
    Floats tmp(TILE*D), expanded(TILE*F), attention(TILE*D), probabilities(n);
    for (uint32_t j = 0; j < D; j += 2) {
      const float freq = std::pow(10000.f, -float(j)/D);
      for (uint32_t t = 0; t < 2*n-1; ++t) {
        const float angle = (int(n)-1-int(t))*freq;
        offsets[t*D+j] = std::sin(angle);
        offsets[t*D+j+1] = std::cos(angle);
      }
    }
    for (const auto& layer : layers) {
      layer.first.apply(q, x.data(), n, tmp.data(), expanded.data());
      layer.attention.apply(q, x.data(), n, offsets.data(), projection.data(), relative.data(),
                            attention.data(), tmp.data(), probabilities.data());
      layer.conv.apply(q, x.data(), n, projection.data(), tmp.data(), expanded.data());
      layer.second.apply(q, x.data(), n, tmp.data(), expanded.data());
      layer.out.apply(x.data(), x.data(), n);
    }
    return x;
  }

  SpeechResult recognize(const float* pcm, uint32_t samples, const SpeechReader&) const override {
    // 80 ms rows share one clock. Context contributes to attention on both
    // sides of a cut, but only the central rows advance the predictor.
    constexpr uint32_t hop = 1280, core = 375, context = 30;
    const uint32_t total = (samples/160+7)/8;
    const uint32_t windows = samples <= 35u*16000 ? 1 : (total+core-1)/core;
    QuantScratch q;
    DurationDecoder::Predictor state;
    uint32_t previous = WORDS;
    std::string text;
    for (uint32_t i = 0; i < windows; ++i) {
      const uint32_t begin = uint32_t(uint64_t(total)*i/windows);
      const uint32_t end = uint32_t(uint64_t(total)*(i+1)/windows);
      const uint32_t first = i ? begin-context : 0;
      const uint32_t length = i+1 == windows ? samples-first*hop : (end+context-first)*hop;
      auto rows = encode(q, pcm+first*hop, length);
      const float* x = rows.data()+(begin-first)*D;
      if (durations) {
        if (!durations->run(q, x, end-begin, pieces, index, state, text)) return {};
      } else if (!greedy(q, x, end-begin, previous, text)) {
        return {};
      }
    }
    const size_t start = text.find_first_not_of(' ');
    if (start == std::string::npos) return {};
    return {text.substr(start, text.find_last_not_of(' ')-start+1), {}};
  }

  bool greedy(QuantScratch& q, const float* x, uint32_t n, uint32_t& previous, std::string& text) const {
    Floats storage(TILE*(WORDS+1));
    auto* expanded = storage.data();
    for (uint32_t t = 0; t < n; t += TILE) {
      const uint32_t count = std::min(TILE, n-t);
      head.apply(q, x+t*D, expanded, count);
      for (uint32_t i = 0; i < count; ++i) {
        const float* row = expanded+i*(WORDS+1);
        uint32_t id = uint32_t(std::max_element(row, row+WORDS+1)-row);
        if (id == 0) return false;
        if (id != WORDS && id != previous) text.append(pieces+index[id], index[id+1]-index[id]);
        previous = id;
      }
    }
    return true;
  }
};

struct RoutedEnglish final : EnglishBranch {
  Mapped file;
  Gate gate;
  std::unique_ptr<conformer::Decoder> decoder;

  EnglishDecision classify(const float* encoded, uint32_t n, bool brief) const override {
    return gate.classify(encoded, n, brief);
  }

  SpeechResult recognize(const float* pcm, uint32_t samples, const SpeechReader& read) const override {
    return decoder ? decoder->recognize(pcm, samples, read) : SpeechResult{};
  }
};

}  // namespace

int open_english(const Header& key, const char* path, std::unique_ptr<EnglishBranch>& out) {
  auto model = std::make_unique<RoutedEnglish>();
  if (int rc = model->file.open_file(path)) return rc;
  Header h;
  std::memcpy(&h, model->file.data, sizeof(h));
  if (std::memcmp(h.magic, "SYNE", 4) || h.bytes != model->file.size ||
      std::memcmp(key.pair, h.pair, 16) || h.d != key.d || h.vocab != V) return SYM_FORMAT;
  Reader r{model->file, h.bits};
  if (!model->gate.read(r)) return SYM_FORMAT;
  if (h.version == 7) {
    // Only the switch is mapped here. The context owns the bilingual reader.
    if (h.d != D || h.enc_layers || h.enc_dim) return SYM_FORMAT;
    model->bilingual = true;
  } else if (h.version >= 3 && h.version <= 6) {
    model->shared = h.version == 4;
    model->decoder = conformer::read_transcription(r, h);
  } else {
    auto branch = std::make_unique<FastConformer>();
    if (int rc = branch->load(r, h)) return rc;
    model->decoder = std::move(branch);
  }
  if ((!model->bilingual && !model->decoder) || !r.ok || r.offset != model->file.size) return SYM_FORMAT;
  out = std::move(model);
  return SYM_OK;
}

}  // namespace songyan::mobile
