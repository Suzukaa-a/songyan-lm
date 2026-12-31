// Acoustic inference for the SenseVoiceSmall weights from the FunASR team, Alibaba Group.
// Model license: https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
#include "mobile_internal.h"
#include "ctc_evidence.h"
#include <utility>

#include "mobile_features.h"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace songyan::mobile {
namespace {

constexpr uint32_t D = 512, BANDS = 80, INPUT = BANDS*7, FF = 2048, HEAD = 128;
constexpr uint32_t FFT = 512, WIN = 400, STRIDE = 160, LAYERS = 70, TILE = 16, FF_TILE = 96;

using features::Normalization;
using features::Linear;
using features::Spectrum;

struct Block {
  Normalization first, second;
  Linear qkv, attention, up, down;
  const float* kernel;
  void read(Reader& r, uint32_t input) {
    first.read(r, input);
    second.read(r, D);
    qkv.read(r, 3*D, input);
    attention.read(r, D, D);
    up.read(r, FF, D);
    down.read(r, D, FF);
    kernel = r.take<float>(11*D);
  }
};

struct ConversationUpdate {
  QMatrix a, b;
  void read(Reader& r, const QMatrix& base, uint32_t rank) {
    a = r.matrix(rank, base.cols);
    b = r.matrix(base.rows, rank);
  }

  void apply(QuantScratch& scratch, const float* src, float* dst, uint32_t count, float* work,
             const float* probabilities, float scale = 1.f) const {
    auto* delta = work + count*a.rows;
    scratch.multiply(a, src, work, count);
    scratch.multiply(b, work, delta, count);
    if (!probabilities) {
      add(dst, delta, scale, count*b.rows);
    } else {
      for (uint32_t i = 0; i < count; ++i)
        add(dst+i*b.rows, delta+i*b.rows, probabilities[i], b.rows);
    }
  }
};

struct TemporalRouter {
  features::GateFrames stem;
  static constexpr uint32_t R = features::GateFrames::R;
  const float *mix = nullptr, *middle, *up, *bias;

  void read(Reader& r) {
    stem.read(r);
    mix = r.take<float>(3*R*R);
    middle = r.take<float>(R);
    up = r.take<float>(4*R);
    bias = r.take<float>(4);
  }

  void classify(const float* pooled, float* scores) const {
    float row[R];
    for (uint32_t j = 0; j < R; ++j)
      row[j] = stem.activate(dot(pooled, mix+j*3*R, 3*R)+middle[j]);
    for (uint32_t k = 0; k < 4; ++k)
      scores[k] = dot(row, up+k*R, R) + bias[k];
  }

  void score(const float* x, uint32_t n, float* scores) const {
    const uint32_t size = n-4;
    Floats frames(size*R);
    float pooled[3*R]{}, row[R];
    stem.project(x, size, pooled, frames.data());
    for (uint32_t t = 0; t < size; ++t) {
      stem.local(frames.data(), size, t, row);
      for (uint32_t j = 0; j < R; ++j) {
        const float y = stem.activate(row[j]);
        pooled[R+j] += y;
        pooled[2*R+j] += y*y;
      }
    }
    for (uint32_t j = 0; j < R; ++j) {
      const float mean = pooled[R+j]/size;
      pooled[R+j] = mean;
      pooled[2*R+j] = std::sqrt(std::max(0.f, pooled[2*R+j]/size-mean*mean)+1.e-5f);
    }
    classify(pooled, scores);
  }

  void probabilities(const float* x, uint32_t n, Floats& result) const {
    // At a switch, keep the same encoder and vary the residual over 2.4 s on either side.
    constexpr uint32_t radius = 40;
    const uint32_t size = n-4;
    Floats frames(size*R), values(size*R);
    float pooled[3*R]{};
    stem.project(x, size, pooled, frames.data());
    for (uint32_t t = 0; t < size; ++t) {
      auto* row = values.data()+t*R;
      stem.local(frames.data(), size, t, row);
      for (uint32_t j = 0; j < R; ++j) row[j] = stem.activate(row[j]);
    }
    // Accumulate the sliding moments at higher precision to avoid cancellation.
    double sum[R]{}, squares[R]{};
    auto collect = [&](uint32_t t, double sign) {
      const auto* row = values.data()+t*R;
      for (uint32_t j = 0; j < R; ++j) {
        sum[j] += sign*row[j];
        squares[j] += sign*row[j]*row[j];
      }
    };
    result.resize(n);
    uint32_t begin = 0, end = 0;
    float query = 0.f;
    for (uint32_t t = 0; t < size; ++t) {
      while (end < size && end <= t+radius) collect(end++, 1.);
      while (begin+radius < t) collect(begin++, -1.);
      for (uint32_t j = 0; j < R; ++j) {
        const double mean = sum[j]/(end-begin);
        pooled[R+j] = float(mean);
        pooled[2*R+j] = float(std::sqrt(std::max(0., squares[j]/(end-begin)-mean*mean)+1.e-5));
      }
      float p[4];
      classify(pooled, p);
      softmax(p, 4);
      query += p[0];
      result[4+t] = p[0];
    }
    std::fill_n(result.begin(), 4, query/size);
  }
};

struct ConversationExpert {
  uint32_t depth = 0, rank = 0;
  const float* router = nullptr;
  TemporalRouter temporal;
  struct Weights { ConversationUpdate qkv, attention, up, down; };
  std::vector<Weights> changes, sustained, duration;
  uint32_t min_frames = 0;

  bool read(Reader& r, const Block* blocks, bool has_sustained, bool has_temporal, bool has_duration) {
    const auto* spec = r.take<uint32_t>(2);
    if (!r.ok) return false;
    depth = spec[0];
    rank = spec[1];
    if (!depth || depth >= 36 || !rank || rank > 128 || rank%8) return false;
    if (has_temporal) temporal.read(r);
    else router = r.take<float>(4*(2*D+1));
    read_weights(r, blocks, changes, rank);
    if (has_sustained) {
      const auto* threshold = r.take<uint32_t>(1);
      if (!r.ok || !*threshold) return false;
      min_frames = *threshold;
      read_weights(r, blocks, sustained, rank);
    }
    if (has_duration) {
      const auto* size = r.take<uint32_t>(1);
      if (!r.ok || !*size || *size > 128 || *size%8) return false;
      read_weights(r, blocks, duration, *size);
      rank = std::max(rank, *size);
    }
    return r.ok;
  }

  void read_weights(Reader& r, const Block* blocks, std::vector<Weights>& destination, uint32_t width) {
    destination.resize(LAYERS-depth);
    for (uint32_t i = depth; i < LAYERS; ++i) {
      auto& w = destination[i-depth];
      const auto& layer = blocks[i];
      w.qkv.read(r, layer.qkv.w, width);
      w.attention.read(r, layer.attention.w, width);
      w.up.read(r, layer.up.w, width);
      w.down.read(r, layer.down.w, width);
    }
  }

  void linear_scores(const float* x, uint32_t n, float* scores) const {
    // The probe consumes the language query and the mean over non-prompt frames.
    float mean[D] = {};
    for (uint32_t t = 4; t < n; ++t) add(mean, x+t*D, 1.f, D);
    for (auto& value : mean) value /= n-4;
    for (uint32_t k = 0; k < 4; ++k) {
      const auto* w = router + k*(2*D+1);
      scores[k] = dot(w, x, D) + dot(w+D, mean, D) + w[2*D];
    }
  }

  const Weights* choose(const float* x, uint32_t n) const {
    float scores[4];
    if (temporal.mix) temporal.score(x, n, scores);
    else linear_scores(x, n, scores);
    if (scores[0] > std::max(scores[1], scores[3]) && scores[0] >= scores[2]) return changes.data();
    if (min_frames && n-4 >= min_frames && std::max(scores[1], scores[2]) > scores[3])
      return sustained.data();
    return nullptr;
  }
};

// The two branches share a single pair of projections. Routing is independent
// at every speech frame. The four query vectors must bypass this update.
struct LanguageResidual {
  const float* gate = nullptr;
  const float* bias = nullptr;
  QMatrix up, down;

  void read(Reader& r, uint32_t width) {
    gate = r.take<float>(2*D);
    bias = r.take<float>(2);
    up = r.matrix(2*width, D);
    down = r.matrix(D, 2*width);
  }

  void apply(QuantScratch& scratch, float* x, uint32_t frames, float* normalized, float* hidden) const {
    for (uint32_t offset = 0; offset < frames; offset += TILE) {
      const uint32_t count = std::min(frames-offset, TILE);
      float scale[TILE];
      float* tile = x+offset*D;
      for (uint32_t i = 0; i < count; ++i) {
        const float* src = tile+i*D;
        float* dst = normalized+i*D;
        float mean = 0.f;
        for (uint32_t j = 0; j < D; ++j) mean += src[j];
        mean /= D;
        for (uint32_t j = 0; j < D; ++j) dst[j] = src[j]-mean;
        const float inv = 1.f/std::sqrt(dot(dst, dst, D)/D+1.e-5f);
        for (uint32_t j = 0; j < D; ++j) dst[j] *= inv;
        scale[i] = .25f*std::sqrt(dot(src, src, D)/D);
      }
      scratch.multiply(up, normalized, hidden, count);
      for (uint32_t i = 0; i < count; ++i) {
        const float* in = normalized+i*D;
        float prob[2] = {dot(in, gate, D)+bias[0], dot(in, gate+D, D)+bias[1]};
        softmax(prob, 2);
        const uint32_t width = up.rows/2;
        for (uint32_t k = 0; k < 2; ++k) {
          float* h = hidden+i*up.rows+k*width;
          const float w = 2.f*prob[k];
          for (uint32_t j = 0; j < width; ++j) h[j] = w*h[j]/(1.f+std::exp(-h[j]));
        }
      }
      scratch.multiply(down, hidden, normalized, count);
      for (uint32_t i = 0; i < count; ++i) add(tile+i*D, normalized+i*D, scale[i], D);
    }
  }
};

struct Residual {
  Normalization voice_norm, norm;
  const float *input, *bias, *output, *offset, *route, *intercept;
  QMatrix project, up, down;
  uint32_t rank, experts;
  void read_voice(Reader& r) {
    voice_norm.read(r, 3*D);
    input = r.take<float>(96*3*D);
    bias = r.take<float>(96);
    output = r.take<float>(96);
    offset = r.take<float>(1);
  }

  void read(Reader& r, uint32_t d, uint32_t rank_, uint32_t experts_) {
    rank = rank_;
    experts = experts_;
    read_voice(r);
    norm.read(r, D);
    project = r.matrix(d, D);
    route = r.take<float>(experts*(D+d));
    intercept = r.take<float>(experts);
    up = r.matrix(rank*experts, D+d);
    down = r.matrix(D, rank*experts);
  }

  bool has_voice(const float* states, uint32_t frames) const {
    float v[3*D]{};
    std::copy_n(states, D, v);
    std::copy_n(states+2*D, D, v+D);
    for (uint32_t i = 0; i < frames; ++i) add(v+2*D, states+(4+i)*D, 1.f/frames, D);
    voice_norm.apply(v, v);
    float score = offset[0];
    for (uint32_t i = 0; i < 96; ++i) {
      float h = bias[i]+dot(v, input+i*3*D, 3*D);
      score += output[i]*h/(1.f+std::exp(-h));
    }
    return score >= 0.f;
  }
};

struct PromptRouter {
  static constexpr uint32_t H = 128, LANG = 4;
  Linear features, context;
  const float *bank, *weight, *bias;

  void read(Reader& r) {
    bank = r.take<float>(LANG*INPUT);
    features.read(r, H, INPUT);
    context.read(r, H, 3*H);
    weight = r.take<float>(LANG*2*H);
    bias = r.take<float>(LANG);
  }

  void apply(float* dst, const float* src, uint32_t count) const {
    QuantScratch scratch;
    Floats hidden((count+2)*H, 0.f), windows(TILE*3*H), out(TILE*H);
    float stats[2*H]{}, scores[LANG];
    for (uint32_t pos = 0; pos < count; pos += TILE) {
      const uint32_t n = std::min(count-pos, TILE);
      auto* x = hidden.data()+(pos+1)*H;
      features.apply(scratch, src+pos*INPUT, x, n);
      for (uint32_t j = 0; j < n*H; ++j) x[j] /= 1.f+std::exp(-x[j]);
    }
    for (uint32_t pos = 0; pos < count; pos += TILE) {
      const uint32_t n = std::min(count-pos, TILE);
      for (uint32_t j = 0; j < n; ++j)
        std::copy_n(hidden.data()+(pos+j)*H, 3*H, windows.data()+j*3*H);
      context.apply(scratch, windows.data(), out.data(), n);
      for (uint32_t j = 0; j < n*H; ++j) {
        const float y = out[j]/(1.f+std::exp(-out[j]));
        stats[j%H] += y;
        stats[H+j%H] += y*y;
      }
    }
    for (uint32_t j = 0; j < H; ++j) {
      stats[j] /= count;
      stats[j+H] = std::sqrt(std::max(0.f, stats[j+H]/count-stats[j]*stats[j])+1.e-5f);
    }
    for (uint32_t j = 0; j < LANG; ++j)
      scores[j] = bias[j]+dot(stats, weight+j*2*H, 2*H);
    softmax(scores, LANG);
    std::fill_n(dst, INPUT, 0.f);
    for (uint32_t j = 0; j < LANG; ++j) add(dst, bank+j*INPUT, scores[j], INPUT);
  }
};

struct FrameRoute {
  static constexpr uint32_t H = 128;
  Normalization input[3], mix;
  Linear project[3], conv[2];
  const float *output, *bias;
  const uint8_t* kinds;
  Floats preference;
  float english_mean = 0.f;

  void read(Reader& r, uint32_t labels) {
    kinds = r.take<uint8_t>(labels);
    for (uint32_t i = 0; i < 3; ++i) {
      input[i].read(r, D);
      project[i].read(r, H, D);
    }
    for (auto& layer : conv) layer.read(r, H, H*5);
    mix.read(r, H);
    output = r.take<float>(3*H);
    bias = r.take<float>(3);
    if (r.ok && (kinds[0] || *std::max_element(kinds, kinds+labels) > 2)) r.ok = false;
  }

  void collect(uint32_t index, const float* x, uint32_t n, Floats& sum, QuantScratch& scratch,
               float* tmp, float* projected) const {
    if (!index) sum.assign(n*H, 0.f);
    for (uint32_t start = 0; start < n; start += TILE) {
      const uint32_t count = std::min(n-start, TILE);
      input[index].apply(x+start*D, tmp, count);
      project[index].apply(scratch, tmp, projected, count);
      add(sum.data()+start*H, projected, 1.f, count*H);
    }
  }

  void finish(const Floats& taps, uint32_t n, QuantScratch& scratch, float* window) {
    // Only the 128-wide sum is retained from the three encoder layers.
    Floats intermediate(n*H);
    preference.resize(n);
    english_mean = 0.f;
    for (int pass = 0; pass < 2; ++pass) {
      const auto& src = pass ? intermediate : taps;
      for (uint32_t start = 0; start < n; start += TILE) {
        const uint32_t count = std::min(n-start, TILE);
        for (uint32_t i = 0; i < count; ++i) {
          for (int j = 0; j < 5; ++j) {
            const int t = int(start+i)+(j-2)*(pass+1);
            float* dst = window+(5*i+j)*H;
            if (t < 0 || t >= int(n)) std::fill_n(dst, H, 0.f);
            else std::copy_n(src.data()+t*H, H, dst);
          }
        }
        auto* out = window+TILE*H*5;
        conv[pass].apply(scratch, window, out, count);
        for (uint32_t i = 0; i < count*H; ++i) out[i] /= 1.f+std::exp(-out[i]);
        if (!pass) {
          std::copy_n(out, count*H, intermediate.data()+start*H);
          continue;
        }
        add(out, taps.data()+start*H, 1.f, count*H);
        mix.apply(out, out, count);
        for (uint32_t i = 0; i < count; ++i) {
          float v[3];
          for (int k = 0; k < 3; ++k) v[k] = bias[k]+dot(output+k*H, out+i*H, H);
          const float han = std::max(v[0], v[2])+std::log1p(std::exp(-std::abs(v[0]-v[2])));
          const float lang = v[1]-han;
          english_mean += 1.f/(1.f+std::exp(-lang));
          preference[start+i] = std::copysign(.5f*std::clamp(std::abs(lang)-1.f, 0.f, 6.f), lang);
        }
      }
    }
    english_mean /= float(n);
  }

  void apply(uint32_t start, uint32_t n, float* values, uint32_t labels,
             const float* preferences) const {
    for (uint32_t i = 0; i < n; ++i, values += labels) {
      const float delta = preferences[start+i];
      if (delta == 0.f || !kinds[std::max_element(values, values+labels)-values]) continue;
      float peak[3] = {-INFINITY, -INFINITY, -INFINITY};
      for (uint32_t j = 0; j < labels; ++j) peak[kinds[j]] = std::max(peak[kinds[j]], values[j]);
      const float offset = std::max(peak[1], peak[2])-std::max(peak[1], peak[2]+delta);
      const float shift[3] = {0.f, offset, offset+delta};
      for (uint32_t j = 0; j < labels; ++j) values[j] += shift[kinds[j]];
    }
  }
};

struct Recognizer final : Acoustic, FrameDecoder {
  Mapped file;
  const float *shift, *scale, *filters, *prompt, *alternate = nullptr;
  const float* written_prompt = nullptr;
  const uint32_t* tokens;
  Block layers[LAYERS];
  LanguageResidual updates[LAYERS];
  Normalization main_norm, final_norm;
  Linear readout;
  Residual residual;
  PromptRouter router;
  FrameRoute route;
  ConversationExpert conversation;
  struct Style {
    Mapped file;
    TemporalRouter gate;
  };
  std::unique_ptr<Style> reading;
  TemporalRouter scale_gate, interference_gate;
  std::vector<Block> tuned, short_turns, overlapping;
  const Block* active_scales = nullptr;
  static constexpr uint32_t SCALE_ROUTING = 16384, SHORT_SCALES = 32768, WRITTEN_NUMBERS = 65536;
  static constexpr uint32_t INTERFERENCE_GATE = 131072, INTERFERENCE_SCALES = 262144;
  static constexpr uint32_t PREFIX = 10;

  int load_style(const Header& key, const char* path) override {
    if (!path) {
      spelling_choice = nullptr;
      spelling_trees = nullptr;
      reading.reset();
      style = {};
      return SYM_OK;
    }
    auto next = std::make_unique<Style>();
    int rc = next->file.open_file(path);
    if (rc) return rc;
    const auto* bytes = next->file.data;
    uint32_t info[2];
    std::memcpy(info, bytes+4, sizeof(info));
    if (std::memcmp(bytes, "SYRG", 4) || info[0] < 1 || info[0] > 3 ||
        info[1] != 10 || std::memcmp(bytes+16, key.pair, 16)) return SYM_FORMAT;
    Reader r{next->file, 8};
    next->gate.read(r);
    static_assert(sizeof(ctc::SpellingChoice) == 160*sizeof(float));
    static_assert(sizeof(ctc::SpellingChoice::Tree) == 40);
    auto* choice = info[0] >= 2 ? r.take<ctc::SpellingChoice>(1) : nullptr;
    auto* trees = info[0] == 3 ? r.take<ctc::SpellingChoice::Forest>(1) : nullptr;
    if (!r.ok || r.offset != next->file.size) return SYM_FORMAT;
    if (choice) {
      if (!std::isfinite(choice->bias)) return SYM_FORMAT;
      for (size_t i = 0; i < choice->COUNT; ++i) {
        if (!std::isfinite(choice->center[i]) || !std::isfinite(choice->slope[i]) ||
            !std::isfinite(choice->inverse[i]) || choice->inverse[i] <= 0) return SYM_FORMAT;
      }
    }
    if (trees) {
      for (const auto& tree : *trees) {
        for (auto ix : tree.feature) if (ix >= choice->COUNT) return SYM_FORMAT;
        for (float v : tree.threshold) if (!std::isfinite(v)) return SYM_FORMAT;
        for (float v : tree.leaf) if (!std::isfinite(v)) return SYM_FORMAT;
      }
    }
    reading = std::move(next);
    spelling_choice = choice;
    spelling_trees = trees;
    return SYM_OK;
  }

  uint32_t labels = 0, mode = 0, frames = 0;
  Floats states;

  int load(const Header& key, const char* path) {
    int status = file.open_file(path);
    if (status) return status;
    Header h;
    std::memcpy(&h, file.data, sizeof(h));
    if (std::memcmp(h.magic, "SYNA", 4) || h.version != 5 || h.bytes != file.size ||
        std::memcmp(key.pair, h.pair, 16) || key.aligned() || h.d != key.d ||
        h.enc_layers != LAYERS || h.enc_dim != D || (h.bits != 8 && h.bits != 4)) return SYM_FORMAT;
    Reader r{file, 8};
    auto layout = r.take<uint32_t>(6);
    if (!r.ok) return SYM_FORMAT;
    labels = layout[0];
    uint32_t rank = layout[1], experts = layout[2];
    mode = layout[3];
    if ((mode & 512) && !(mode & 128)) return SYM_FORMAT;
    if ((mode & (1024 | 2048)) && !(mode & 512)) return SYM_FORMAT;
    if ((mode & 4096) && (!(mode & 2048) || (mode & 1024))) return SYM_FORMAT;
    if ((mode & 8192) && !(mode & 4096)) return SYM_FORMAT;
    if ((mode & INTERFERENCE_SCALES) && !(mode & INTERFERENCE_GATE)) return SYM_FORMAT;
    if ((mode & (SHORT_SCALES | WRITTEN_NUMBERS | INTERFERENCE_GATE)) && !(mode & SCALE_ROUTING)) return SYM_FORMAT;
    const uint32_t base_mode = mode & ~(128u | 256u | 512u | 1024u | 2048u | 4096u | 8192u | SCALE_ROUTING | SHORT_SCALES | WRITTEN_NUMBERS | INTERFERENCE_GATE | INTERFERENCE_SCALES);
    const bool routed = base_mode == 32 || base_mode == 36 || base_mode == 96 || base_mode == 100;
    if (labels < 5 || labels > V || (mode > 31 && !routed) ||
        (mode != 4 && !routed && (mode&22) && !(mode&1)) ||
        ((mode&1) && ((experts != 1 && experts != 3) || rank != 288/experts))) return SYM_FORMAT;
    shift = r.take<float>(INPUT);
    scale = r.take<float>(INPUT);
    filters = r.take<float>(BANDS*(FFT/2));
    prompt = r.take<float>(4*INPUT);
    // The first layer has 560 columns. Only the 512-wide blocks use complete groups of 32.
    const auto first = h.bits == 4 ? layout[4] : LAYERS;
    const auto stop = h.bits == 4 ? layout[5] : LAYERS;
    if (h.bits == 4 && (!first || first >= stop || stop > LAYERS)) return SYM_FORMAT;
    if ((mode & SCALE_ROUTING) && (first != PREFIX || !(mode & 32))) return SYM_FORMAT;
    for (uint32_t i = 0; i < LAYERS; ++i) {
      r.bits = i >= first && i < stop ? 4 : 8;
      layers[i].read(r, i ? D : INPUT);
    }
    r.bits = 8;
    main_norm.read(r, D);
    final_norm.read(r, D);
    tokens = r.take<uint32_t>(labels);
    readout.read(r, labels, D);
    if (mode & 1) residual.read(r, h.d, rank, experts);
    else if (mode & 4) residual.read_voice(r);
    if (mode & 8) router.read(r);
    if (mode & 32) route.read(r, labels);
    if (mode & 64) alternate = r.take<float>(INPUT);
    if (mode & 128) {
      if (!experts || experts > LAYERS || !rank || rank > FF/2 || rank%16) return SYM_FORMAT;
      const auto* indices = r.take<uint32_t>(experts);
      if (!r.ok) return SYM_FORMAT;
      for (uint32_t i = 0; i < experts; ++i) {
        const auto layer = indices[i];
        if (!layer || layer > LAYERS || updates[layer-1].gate) return SYM_FORMAT;
        updates[layer-1].read(r, rank);
      }
    }
    if (mode & 256) {
      struct Lexicon { uint32_t count, bytes; float reward, penalty; };
      const auto* lex = r.take<Lexicon>(1);
      if (!r.ok) return SYM_FORMAT;
      const auto n = size_t(lex->count)+1;
      const auto* offsets = r.take<uint32_t>(n);
      const auto* data = r.take<char>(lex->bytes);
      if (!r.ok) return SYM_FORMAT;
      spellings = {{offsets, n}, {data, lex->bytes}, lex->reward, lex->penalty};
      if (!spellings.valid()) return SYM_FORMAT;
    }
    if ((mode & 512) && !conversation.read(r, layers, mode & 1024, mode & 2048, mode & 8192)) return SYM_FORMAT;
    if (mode & SCALE_ROUTING) {
      scale_gate.read(r);
      auto load_scales = [&](std::vector<Block>& bank) {
        bank.assign(layers+first, layers+stop);
        for (auto& layer : bank) {
          for (auto* op : {&layer.qkv, &layer.attention, &layer.up, &layer.down}) {
            auto& m = op->w;
            m.scales_f16 = r.take<uint16_t>(size_t(m.rows)*m.cols/m.group_size);
          }
        }
      };
      load_scales(tuned);
      if (mode & SHORT_SCALES) load_scales(short_turns);
      if (mode & INTERFERENCE_SCALES) load_scales(overlapping);
      if (mode & WRITTEN_NUMBERS) written_prompt = r.take<float>(INPUT);
      if (mode & INTERFERENCE_GATE) interference_gate.read(r);
    }
    if (!r.ok || r.offset != file.size || tokens[0] != 0) return SYM_FORMAT;
    for (uint32_t i = 1; i < labels; ++i)
      if (tokens[i] < 288 || tokens[i] >= 22088) return SYM_FORMAT;
    return SYM_OK;
  }
  int prepare(const float* pcm, uint32_t samples, SpeechInterrupt) override;
  void encode(Floats& x, uint32_t n, bool brief, bool test_reading);
  void clear() override {
    Floats().swap(states);
    intermediate = {};
    Floats().swap(route.preference);
    other = {};
    first_lattice.clear();
    short_reply = false;
    frames = 0;
  }
  int review(const float* pcm, uint32_t samples, int view) override;
  int analyze(const float* pcm, uint32_t samples, const float* first_prompt, uint32_t pad = 0);
  struct View {
    const float* encoded;
    const float* preference;
    uint32_t count;
  };
  struct {
    Floats states, preference;
    uint32_t frames = 0;
    bool blocks = false;
  } other;
  std::vector<ctc::Frame> first_lattice;
  View primary() const { return {states.data()+4*D, route.preference.data(), frames}; }
  void project(View view, uint32_t start, uint32_t n, QuantScratch& scratch, float* scores) const;
  void extract(View view, std::vector<ctc::Frame>& out) const;
  void rescore(View view, std::vector<ctc::Path>& options) const;
  std::vector<std::vector<ctc::Path>> hypotheses(std::span<const ctc::Frame> first,
                                                 uint32_t width) const override;
  FrameDecoder* frame_decoder() noexcept override { return this; }
  int lattice(std::vector<ctc::Frame>& out) const override;
  void cross(uint32_t, float*) override {}
  const float* projected(uint32_t& count) const noexcept override { count = frames; return states.data()+4*D; }
  int decode(const QMatrix& embed, void* context, Step step, uint32_t capacity,
             uint32_t* ids, uint32_t limit, int* stop) override;
};

int Recognizer::prepare(const float* pcm, uint32_t samples, SpeechInterrupt) {
  written = false;
  int result = analyze(pcm, samples, prompt);
  // Stop at the style gate before repeating the prefix with the chosen query.
  // Both time offsets then use this query without retaining a second feature buffer.
  if (!result && written) result = analyze(pcm, samples, prompt);
  // A weak prefix can hide an English turn. The full encoder sees the
  // switch boundaries before the multilingual search has to rank a beam.
  if (!result && english && (mode & 32) && !min_english_words) {
    if (samples >= 15u*16000) {
      if (route.english_mean >= .97f) min_english_words = 8;
    } else if (!english->shared && samples >= 2u*16000 && route.english_mean >= .9f) {
      min_english_words = 3;
    }
  }
  return result;
}

int Recognizer::review(const float* pcm, uint32_t samples, int view) {
  if (view == SYM_REVIEW_EXTENDED) {
    other.blocks = samples > 8u*16000;
    view = other.blocks ? SYM_REVIEW_OFFSET : SYM_REVIEW_ADAPTIVE;
  }
  if (view != SYM_REVIEW_OFFSET && view != SYM_REVIEW_MANDARIN && view != SYM_REVIEW_ADAPTIVE) return SYM_INVALID;
  if (!(mode & 32) || (view == SYM_REVIEW_MANDARIN && !alternate)) return SYM_INVALID;
  if (samples > 8u*16000 && !other.blocks) return SYM_OK;
  if ((mode & 4) && !residual.has_voice(states.data(), frames)) return SYM_OK;
  if (view == SYM_REVIEW_ADAPTIVE) {
    extract(primary(), first_lattice);
    const auto paths = ctc::review_paths(first_lattice, 12);
    // Calibrated on held-out short utterances across all five language groups.
    if (ctc::path_cost(first_lattice, paths.front()) <= .056f) return SYM_OK;
    view = SYM_REVIEW_OFFSET;
  }
  const uint32_t pad = (view == SYM_REVIEW_OFFSET ? 150 : 240)*16;
  // Only projected frames survive this call. The primary pass owns the voice decision.
  other.states.swap(states);
  other.preference.swap(route.preference);
  const auto original_frames = frames;
  int rc = analyze(pcm, samples, view == SYM_REVIEW_OFFSET ? prompt : alternate, pad);
  other.states.swap(states);
  other.preference.swap(route.preference);
  other.frames = frames;
  frames = original_frames;
  return rc;
}

int Recognizer::analyze(const float* pcm, uint32_t samples, const float* first_prompt, uint32_t pad) {
  static const Spectrum spectrum;
  const uint32_t n = 1+(samples+2*pad-WIN)/STRIDE;
  frames = (n+5)/6;
  const uint32_t total = frames+4;
  states.resize(total*INPUT);
  std::copy_n(first_prompt, INPUT, states.data());
  std::copy_n(prompt+INPUT, 3*INPUT, states.data()+INPUT);
  if (written) std::copy_n(written_prompt, INPUT, states.data()+3*INPUT);
  {
    Floats feats(n*BANDS);
    // Virtual silence keeps the same time grid as a padded copy, including
    // windows straddling the first and last samples of the recording.
    for (uint32_t k = 0; k < n; ++k) {
      const uint32_t start = k*STRIDE;
      auto* target = feats.data()+k*BANDS;
      if (start >= pad && start+WIN <= pad+samples) {
        spectrum.mel(pcm+(start-pad), filters, target);
      } else {
        float edge[WIN]{};
        const auto begin = std::max(start, pad), end = std::min(start+WIN, pad+samples);
        if (begin < end) std::copy_n(pcm+(begin-pad), end-begin, edge+(begin-start));
        spectrum.mel(edge, filters, target);
      }
    }
    for (uint32_t t = 0; t < frames; ++t) {
      auto* row = states.data()+(4+t)*INPUT;
      for (int j = 0; j < 7; ++j) {
        const int src = std::clamp(int(t*6)+j-3, 0, int(n)-1);
        for (uint32_t b = 0; b < BANDS; ++b) {
          const auto c = j*BANDS+b;
          row[c] = (feats[src*BANDS+b]+shift[c])*scale[c];
        }
      }
    }
  }
  if (mode & 8) router.apply(states.data(), states.data()+4*INPUT, frames);
  for (uint32_t j = 0; j < INPUT/2; ++j) {
    const float freq = std::exp(-std::log(10000.f)*j/(INPUT/2-1));
    for (uint32_t i = 0; i < total; ++i) {
      auto* x = states.data()+i*INPUT+j;
      const float phase = (i+1)*freq;
      x[0] = x[0]*std::sqrt(float(D))+std::sin(phase);
      x[INPUT/2] = x[INPUT/2]*std::sqrt(float(D))+std::cos(phase);
    }
  }
  encode(states, total, !short_turns.empty() && samples < 2u*16000,
         written_prompt && samples >= 8u*16000 && other.states.empty() && !written);
  return SYM_OK;
}

}  // namespace

// Parallelize independent queries, preserving the scalar order of both sums.
// This avoids changing a low-margin word at a language transition.
void acoustic_attention(const float* queries, const float* kv, float* context, float* probs,
                        uint32_t n, uint32_t count) {
  if (!count) return;
  const uint32_t groups = (count + 3) / 4;
  parallel_chunks(groups, 1, [&](uint32_t g_begin, uint32_t g_end) {
    const uint32_t q_begin = g_begin * 4;
    const uint32_t q_end = std::min(g_end * 4, count);
    std::fill_n(context + size_t(q_begin) * D, size_t(q_end - q_begin) * D, 0.f);
    Floats local;
    float* p = probs;
    if (!p || g_begin > 0) {
      local.resize(size_t(4) * n);
      p = local.data();
    }
    uint32_t first = q_begin;
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (; first+4 <= q_end; first += 4) {
      for (uint32_t h = 0; h < D; h += HEAD) {
        const float* q = queries + size_t(first)*D+h;
        alignas(16) float columns[4*HEAD];
        for (uint32_t d = 0; d < HEAD; d += 4) {
          float32x4x4_t packed;
          for (uint32_t b = 0; b < 4; ++b) packed.val[b] = vld1q_f32(q+b*D+d);
          vst4q_f32(columns+4*d, packed);
        }
        const float* keys = kv+h;
        uint32_t j = 0;
        for (; j+4 <= n; j += 4) {
          auto* k = keys+size_t(j)*2*D;
          // The scalar dot rounds each product before summing. A fused
          // multiply-add here can change low-margin paths on long recordings.
          float32x4_t acc[4]{};
          for (uint32_t d = 0; d < HEAD; ++d) {
            auto a = vld1q_f32(columns+4*d);
            for (uint32_t t = 0; t < 4; ++t)
              acc[t] = vaddq_f32(acc[t], vmulq_n_f32(a, k[t*2*D+d]));
          }
          alignas(16) float tmp[16];
          for (uint32_t t = 0; t < 4; ++t) vst1q_f32(tmp+4*t, acc[t]);
          auto block = vld4q_f32(tmp);
          for (uint32_t b = 0; b < 4; ++b)
            vst1q_f32(p+b*n+j, vdivq_f32(block.val[b], vdupq_n_f32(std::sqrt(float(HEAD)))));
        }
        for (uint32_t b = 0; b < 4; ++b) {
          for (uint32_t t = j; t < n; ++t)
            p[b*n+t] = dot(q+b*D, keys+size_t(t)*2*D, HEAD)/std::sqrt(float(HEAD));
          softmax(p+b*n, n);
        }
        float* dest = context+size_t(first)*D+h;
        for (uint32_t t = 0; t < n; ++t) {
          auto* v = kv+size_t(t)*2*D+D+h;
          for (uint32_t d = 0; d < HEAD; d += 4) {
            auto value = vld1q_f32(v+d);
            for (uint32_t b = 0; b < 4; ++b) {
              auto* out = dest+b*D+d;
              vst1q_f32(out, vfmaq_n_f32(vld1q_f32(out), value, p[b*n+t]));
            }
          }
        }
      }
    }
#endif
    for (; first < q_end; ++first) {
      for (uint32_t head = 0; head < D; head += HEAD) {
        const float* q = queries+size_t(first)*D+head;
        for (uint32_t j = 0; j < n; ++j)
          p[j] = dot(q, kv+size_t(j)*2*D+head, HEAD)/std::sqrt(float(HEAD));
        softmax(p, n);
        float* out = context+size_t(first)*D+head;
        for (uint32_t j = 0; j < n; ++j)
          add(out, kv+size_t(j)*2*D+D+head, p[j], HEAD);
      }
    }
  });
}

namespace {

void Recognizer::encode(Floats& x, uint32_t n, bool brief, bool test_reading) {
  QuantScratch scratch;
  const uint32_t ff_tile = std::min(std::max(n, TILE), FF_TILE);
  // qkv holds [n, 3*D] during projection; after in-place compaction its first
  // [n, 2*D] holds K/V and its upper [n, D] holds the attention context.
  Floats taps, qkv(size_t(n)*3*D), norm(size_t(std::max(n, TILE))*INPUT), ff(size_t(ff_tile)*FF), probs(size_t(4)*n);
  Floats work, probabilities;
  using Weights = ConversationExpert::Weights;
  const Weights* active = nullptr;
  float duration_gain = 0.f;
  for (uint32_t layer = 0; layer < LAYERS; ++layer) {
    if (english && layer == PREFIX && other.states.empty() && !written) {
      const auto language = english->classify(x.data(), n, brief);
      min_english_words = language.decode ? 3 : 0;
      brief = brief && !language.likely;
    }
    // Both time offsets share the route inferred from the unpadded speech.
    if (!tuned.empty() && layer == PREFIX && other.states.empty() && !written) {
      float p[4];
      scale_gate.score(x.data(), n, p);
      softmax(p, 4);
      const bool reading_or_dialect = p[0]+p[2] > .5f;
      short_reply = brief && !reading_or_dialect;
      active_scales = reading_or_dialect ? tuned.data() :
                      short_reply ? short_turns.data() : nullptr;
      // Keep the language, short-reply decoding rules and number prompt.
      // Only the packed weight scales change in the presence of another voice.
      if ((mode & INTERFERENCE_GATE) && (!reading_or_dialect || !overlapping.empty())) {
        float condition[4];
        interference_gate.score(x.data(), n, condition);
        softmax(condition, 4);
        // Require 9:1 odds to protect clean conversations from spurious switches.
        if (condition[3] > .9f) {
          active_scales = overlapping.empty() ? tuned.data() : overlapping.data();
        }
      }
      if (test_reading && p[0] > .7f) {
        written = true;
        return;
      }
    }
    const auto& block = active_scales && layer >= PREFIX && layer-PREFIX < tuned.size()
                          ? active_scales[layer-PREFIX] : layers[layer];
    if (reading && layer == PREFIX && other.states.empty()) {
      reading->gate.score(x.data(), n, style.data());
      softmax(style.data(), 4);
    }
    if (conversation.depth && layer == conversation.depth && n > 4) {
      if (mode & 4096) {
        conversation.temporal.probabilities(x.data(), n, probabilities);
        active = conversation.changes.data();
        // Each stacked frame covers 60 ms. Leave the first ten seconds of
        // the duration range unchanged, then ramp up to full weight at 20 s.
        if (!conversation.duration.empty())
          duration_gain = std::clamp(float(n-4)*.006f-1.f, 0.f, 1.f);
      } else {
        active = conversation.choose(x.data(), n);
      }
      if (active) work.resize(size_t(std::min(n, FF_TILE))*(FF+conversation.rank));
    }
    const auto* change = active ? active+(layer-conversation.depth) : nullptr;
    auto adapt = [&](ConversationUpdate Weights::*part, const float* src, float* dst,
                     uint32_t start, uint32_t count) {
      if (!change) return;
      const auto& main_part = change->*part;
      const uint32_t in_cols = main_part.a.cols, out_rows = main_part.b.rows;
      for (uint32_t offset = 0; offset < count; offset += FF_TILE) {
        const uint32_t chunk = std::min(count-offset, FF_TILE);
        const float* s = src + size_t(offset)*in_cols;
        float* d = dst + size_t(offset)*out_rows;
        const float* scale = probabilities.empty() ? nullptr : probabilities.data()+start+offset;
        main_part.apply(scratch, s, d, chunk, work.data(), scale);
        if (duration_gain > 0.f) {
          // Both low-rank branches reuse the same tile scratch and original input.
          const auto& extra = conversation.duration[layer-conversation.depth];
          (extra.*part).apply(scratch, s, d, chunk, work.data(), nullptr, duration_gain);
        }
      }
    };
    block.first.apply(x.data(), norm.data(), n);
    block.qkv.apply(scratch, norm.data(), qkv.data(), n);
    adapt(&Weights::qkv, norm.data(), qkv.data(), 0, n);
    // First-layer input is wider than its output. Now that all n*INPUT floats
    // have been consumed above, clear x to n*D zeros for the residual stream.
    if (layer == 0) std::fill_n(x.data(), size_t(n)*D, 0.f);
    float* queries = norm.data();
    float* kv = qkv.data();
    for (uint32_t t = 0; t < n; ++t) {
      const float* row = qkv.data() + size_t(t)*3*D;
      std::copy_n(row, D, queries + size_t(t)*D);
      std::copy(row+D, row+3*D, kv + size_t(t)*2*D);
    }
    float* context = qkv.data() + size_t(n)*2*D;
    acoustic_attention(queries, kv, context, probs.data(), n, n);
    for (uint32_t t = 0; t < n; ++t) {
      float* y = x.data() + size_t(t)*D;
      add(y, kv + size_t(t)*2*D+D, 1.f, D);
      for (int k = 0; k < 11; ++k) {
        int j = int(t)+k-5;
        if (j < 0 || j >= int(n)) continue;
        const float* v = kv + size_t(j)*2*D+D;
        for (uint32_t d = 0; d < D; ++d) y[d] += v[d]*block.kernel[k*D+d];
      }
    }
    block.attention.apply(scratch, context, norm.data(), n);
    adapt(&Weights::attention, context, norm.data(), 0, n);
    add(x.data(), norm.data(), 1.f, n*D);
    for (uint32_t start = 0; start < n; start += FF_TILE) {
      const uint32_t count = std::min(n-start, FF_TILE);
      float* dest = x.data() + size_t(start)*D;
      block.second.apply(dest, norm.data(), count);
      block.up.apply(scratch, norm.data(), ff.data(), count);
      adapt(&Weights::up, norm.data(), ff.data(), start, count);
      for (uint32_t i = 0; i < count*FF; ++i) ff[i] = std::max(ff[i], 0.f);
      block.down.apply(scratch, ff.data(), norm.data(), count);
      adapt(&Weights::down, ff.data(), norm.data(), start, count);
      add(dest, norm.data(), 1.f, count*D);
    }
    if (updates[layer].gate)
      updates[layer].apply(scratch, x.data()+4*D, n-4, norm.data(), ff.data());
    if ((mode & 32) && (layer == 15 || layer == 31 || layer == 49)) {
      const uint32_t id = layer == 15 ? 0 : layer == 31 ? 1 : 2;
      if (english && english->shared && other.states.empty())
        intermediate[id].assign(x.data()+4*D, x.data()+n*D);
      route.collect(id, x.data()+4*D, frames, taps, scratch, norm.data(), context);
      if (id == 2) route.finish(taps, frames, scratch, ff.data());
    }
    if (layer == 49) main_norm.apply(x.data(), x.data(), n);
  }
  final_norm.apply(x.data(), x.data(), n);
}

template <uint32_t K>
void top_labels(const float* logits, uint32_t first, uint32_t labels, uint32_t* ids, float* p) {
  std::fill_n(p, K, -INFINITY);
  for (uint32_t i = first; i < labels; ++i) {
    if (logits[i] <= p[K-1]) continue;
    uint32_t k = K-1;
    while (k && logits[i] > p[k-1]) {
      p[k] = p[k-1];
      ids[k] = ids[k-1];
      --k;
    }
    p[k] = logits[i];
    ids[k] = i;
  }
}

int Recognizer::lattice(std::vector<ctc::Frame>& out) const {
  // Block reranking and per-frame residuals are alternative decoding methods.
  if ((mode & 1) || labels < 9) return SYM_INVALID;
  if ((mode & 4) && !residual.has_voice(states.data(), frames)) { out.clear(); return 0; }
  if (first_lattice.empty()) extract(primary(), out);
  else out = first_lattice;
  return SYM_OK;
}

void Recognizer::project(View view, uint32_t start, uint32_t n, QuantScratch& scratch,
                         float* scores) const {
  readout.apply(scratch, view.encoded+start*D, scores, n);
  if (mode & 32) route.apply(start, n, scores, labels, view.preference);
}

void Recognizer::extract(View view, std::vector<ctc::Frame>& out) const {
  out.resize(view.count);
  Floats scores(TILE*labels);
  QuantScratch scratch;
  for (uint32_t start = 0; start < view.count; start += TILE) {
    const uint32_t n = std::min(view.count-start, TILE);
    project(view, start, n, scratch, scores.data());
    for (uint32_t i = 0; i < n; ++i) {
      auto& row = out[start+i];
      const auto* values = scores.data()+i*labels;
      top_labels<8>(values, 1, labels, row.ids.data(), row.weights.data());
      float peak = row.weights[0];
      row.blank = values[0]-peak;
      for (auto& id : row.ids) id = tokens[id];
      for (auto& weight : row.weights) weight -= peak;
    }
  }
}

void Recognizer::rescore(View view, std::vector<ctc::Path>& options) const {
  // A word heard on one pass can fall outside the other pass's top eight.
  // Revisit the output projection in small tiles, keeping only requested rows.
  std::vector<int> col(V, -1);
  col[0] = 0;
  uint32_t count = 1;
  for (const auto& path : options) {
    for (auto id : path.tokens) if (col[id] == -1) col[id] = int(count++);
  }
  std::vector<uint32_t> source(count);
  for (uint32_t j = 1; j < labels; ++j)
    if (col[tokens[j]] >= 0) source[col[tokens[j]]] = j;
  Floats scores(TILE*labels), selected(view.count*count);
  QuantScratch scratch;
  for (uint32_t start = 0; start < view.count; start += TILE) {
    const uint32_t n = std::min(view.count-start, TILE);
    project(view, start, n, scratch, scores.data());
    for (uint32_t i = 0; i < n; ++i) {
      const auto* row = scores.data()+i*labels;
      float* dst = selected.data()+(start+i)*count;
      float best = row[0];
      for (uint32_t j = 0; j < count; ++j) best = std::max(best, row[source[j]]);
      // Subtracting a per-frame constant leaves all likelihood differences intact.
      for (uint32_t j = 0; j < count; ++j) dst[j] = row[source[j]]-best;
    }
  }
  for (auto& path : options) {
    path.score += .5f*ctc::aligned_score(view.count, path.tokens, [&](size_t t, uint32_t id) {
      return selected[t*count+col[id]];
    });
  }
}

std::vector<std::vector<ctc::Path>> Recognizer::hypotheses(std::span<const ctc::Frame> first,
                                                            uint32_t width) const {
  if (!other.frames) return ctc::segments(first, width);
  View additional{other.states.data()+4*D, other.preference.data(), other.frames};
  std::vector<ctc::Frame> second;
  extract(additional, second);
  const auto partitions = other.blocks ? ctc::review_blocks(first, second) :
      std::vector<ctc::ReviewBlock>{{0, frames, 0, other.frames}};
  std::vector<std::vector<ctc::Path>> result;
  const auto original = primary();
  for (auto [a, n, b, m] : partitions) {
    auto& options = result.emplace_back();
    auto collect = [&](std::vector<ctc::Frame> peaks) {
      for (auto& path : ctc::review_paths(std::move(peaks), width)) {
        if (std::none_of(options.begin(), options.end(), [&](auto& p){ return path.tokens == p.tokens; }))
          options.push_back({std::move(path.tokens), 0.f});
      }
    };
    collect({first.begin()+a, first.begin()+a+n});
    collect({second.begin()+b, second.begin()+b+m});
    rescore({original.encoded+a*D, original.preference+a, n}, options);
    rescore({additional.encoded+b*D, additional.preference+b, m}, options);
  }
  return result;
}

uint32_t choose_word(const float* scores, uint32_t labels, const QMatrix& head, const float* delta) {
  uint32_t ids[5]{};
  float p[5] = {scores[0]}, change[5];
  top_labels<4>(scores, 1, labels, ids+1, p+1);
  const uint32_t anchor = p[0] >= p[1] ? 0 : 1;
  // The correction is linear before clipping. The common bias cancels, so only five
  // weight rows need to be read, even when the acoustic vocabulary has 20k entries.
  for (uint32_t j = 0; j < 5; ++j) {
    const auto* row = reinterpret_cast<const int8_t*>(head.data)+ids[j]*D;
    float shift = 0;
    for (uint32_t k = 0; k < D; ++k) shift += float(row[k])*delta[k];
    change[j] = shift*head.scales[ids[j]];
  }
  for (uint32_t j = 0; j < 5; ++j)
    p[j] += 4.f*std::tanh((change[j]-change[anchor])*.25f);
  return ids[std::max_element(p, p+5)-p];
}

void add_hypotheses(const float* logits, uint32_t labels, const uint32_t* tokens, const QMatrix& embed,
                    float* dst) {
  uint32_t ids[4]{};
  float p[4];
  top_labels<4>(logits, 0, labels, ids, p);
  softmax(p, 4);
  for (uint32_t i = 0; i < 4; ++i) {
    const uint32_t token = ids[i] ? tokens[ids[i]] : 15;
    const auto* word = reinterpret_cast<const int8_t*>(embed.data)+token*embed.cols;
    const float mass = p[i]*embed.scales[token];
    for (uint32_t j = 0; j < embed.cols; ++j) dst[j] += word[j]*mass;
  }
}

int Recognizer::decode(const QMatrix& embed, void* context, Step step, uint32_t capacity,
                       uint32_t* ids, uint32_t limit, int* stop) {
  *stop = SYM_EOS;
  if ((mode & 4) && !residual.has_voice(states.data(), frames)) return 0;
  if ((mode & 2) && capacity < frames) return SYM_LIMIT;
  const uint32_t d = embed.cols;
  Floats scores(TILE*labels), features(TILE*D), merged(TILE*(D+d)), delta(TILE*D);
  Floats activation(TILE*288), text(TILE*d);
  QuantScratch scratch;
  uint32_t previous = 0, length = 0;
  for (uint32_t start = 0; start < frames; start += TILE) {
    const uint32_t n = std::min(frames-start, TILE);
    const float* src = states.data()+(start+4)*D;
    if (!(mode & 1) || (mode & 2) || (mode & 16)) readout.apply(scratch, src, scores.data(), n);
    if (mode & 32) route.apply(start, n, scores.data(), labels, route.preference.data());
    if (mode & 1) {
      residual.norm.apply(src, features.data(), n);
      scratch.multiply(residual.project, features.data(), text.data(), n);
      for (uint32_t i = 0; i < n; ++i) {
        auto* x = text.data()+i*d;
        for (uint32_t j = 0; j < d; ++j) x[j] *= .15f;
        auto* joint = merged.data()+i*(D+d);
        std::copy_n(features.data()+i*D, D, joint);
        if (mode & 2) {
          add_hypotheses(scores.data()+i*labels, labels, tokens, embed, x);
          std::copy_n(step(context, x), d, joint+D);
        } else {
          std::copy_n(x, d, joint+D);
        }
      }
      scratch.multiply(residual.up, merged.data(), activation.data(), n);
      for (uint32_t i = 0; i < n; ++i) {
        float p[3];
        const auto* z = merged.data()+i*(D+d);
        for (uint32_t j = 0; j < residual.experts; ++j)
          p[j] = dot(z, residual.route+j*(D+d), D+d)+residual.intercept[j];
        softmax(p, residual.experts);
        for (uint32_t j = 0; j < residual.experts; ++j) {
          auto* y = activation.data()+i*288+j*residual.rank;
          for (uint32_t k = 0; k < residual.rank; ++k)
            y[k] = y[k]*p[j]/(1.f+std::exp(-y[k]));
        }
      }
      scratch.multiply(residual.down, activation.data(), delta.data(), n);
      if (!(mode & 16)) {
        add(delta.data(), src, 1.f, n*D);
        readout.apply(scratch, delta.data(), scores.data(), n);
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      const auto* row = scores.data()+i*labels;
      uint32_t best = (mode & 16) ? choose_word(row, labels, readout.w, delta.data()+i*D)
                                  : uint32_t(std::max_element(row, row+labels)-row);
      if (best && best != previous) {
        if (length == limit) { *stop = SYM_TOKEN_BUDGET; return int(length); }
        ids[length++] = tokens[best];
      }
      previous = best;
    }
  }
  return int(length);
}

}  // namespace

int open_ctc(const Header& keyboard, const char* path, std::unique_ptr<Acoustic>& out) {
  auto model = std::make_unique<Recognizer>();
  int status = model->load(keyboard, path);
  if (status == SYM_OK) out = std::move(model);
  return status;
}

}  // namespace songyan::mobile
