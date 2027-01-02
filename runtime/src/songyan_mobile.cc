#include "mobile_internal.h"
#include "key_alignment.h"
#include "key_encoder.h"
#include "ctc_evidence.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

using namespace songyan::mobile;

namespace {
struct AttentionDelta {
  const float *a = nullptr, *b = nullptr;
  void read(Reader& r, const QMatrix& matrix, uint32_t rank) {
    a = r.take<float>(rank*matrix.cols);
    b = r.take<float>(rank*matrix.rows);
  }
  void add(const QMatrix& matrix, uint32_t rank, const float* x, float* y) const {
    float hidden[32];
    for (uint32_t k = 0; k < rank; ++k) hidden[k] = dot(a+k*matrix.cols, x, matrix.cols);
    for (uint32_t i = 0; i < matrix.rows; ++i) y[i] += dot(b+i*rank, hidden, rank);
  }
};

struct Layer {
  uint32_t rank = 0;
  AttentionDelta dq, dv;
  const float *attn, *qn, *kn, *ffn, *router, *bias;
  const float* language_gate = nullptr;
  QMatrix q, k, v, o;
  QMatrix gate, up, down;
  QMatrix text_gate, text_up, text_down;
  std::array<QMatrix, E> expert_gu, expert_down;
  void read(Reader& r, const Header& h, uint32_t layer) {
    const uint32_t d = h.d;
    attn = r.take<float>(d);
    const uint32_t dim = h.head_dim();
    qn = r.take<float>(dim);
    kn = r.take<float>(dim);
    q = r.matrix(h.heads * dim, d);
    k = r.matrix(h.kv_heads * dim, d);
    v = r.matrix(h.kv_heads * dim, d);
    o = r.matrix(d, h.heads * dim);
    ffn = r.take<float>(d);
    if (h.response) {
      text_gate = r.matrix(h.response, d, true);
      text_up = r.matrix(h.response, d, true);
      text_down = r.matrix(d, h.response, true);
    }
    if (h.routed) {
      router = r.take<float>(E * d);
      bias = r.take<float>(E);
      if (layer >= h.layers - h.language_layers) language_gate = r.take<float>(3 * (E + 1) * d);
    }
    gate = r.matrix(h.shared, d);
    up = r.matrix(h.shared, d);
    down = r.matrix(d, h.shared);
    for (uint32_t j = 0; j < h.routed; ++j) {
      expert_gu[j] = r.matrix(2 * h.expert, d);
      expert_down[j] = r.matrix(d, h.expert);
    }
  }
};

// A different spelling or word split can produce the same Han prefix. Only
// neural scores and the last KV column depend solely on the written text.
struct ComposeMemo {
  struct Entry {
    uint64_t age = 0;
    std::string text;
    std::vector<PackedKV<HD>> last;
    std::vector<float> hidden;
    float high, logsum;
  };
  std::array<Entry, 96> entries;
  std::vector<uint32_t> prompt;
  uint64_t clock = 0;

  Entry& lookup(const std::string& text) {
    auto* oldest = &entries.front();
    for (auto& e : entries) {
      if (e.age && e.text == text) return e;
      if (e.age < oldest->age) oldest = &e;
    }
    oldest->age = 0;
    oldest->text = text;
    return *oldest;
  }
};

}  // namespace

struct sym_model {
  Mapped file;
  Header h{};
  const uint32_t* offsets;
  const uint32_t* costs = nullptr;
  const char* blob = nullptr;
  const uint8_t* output = nullptr;
  const uint16_t* paths = nullptr;
  uint32_t primary_rows = 0;
  bool long_only = false;
  bool bilingual() const { return primary_rows == 32768; }
  float margin_scale = 1.f;
  const float* final_norm;
  std::vector<uint16_t> sorted;
  uint32_t max_ascii = 1;
  QMatrix embed;
  std::vector<Layer> layers;
  std::string_view piece(uint32_t i) const {
    return {blob + offsets[i], offsets[i + 1] - offsets[i]};
  }
  int find(std::string_view key) const {
    auto it = std::lower_bound(sorted.begin(), sorted.end(), key,
                               [&](uint16_t id, std::string_view v) { return piece(id) < v; });
    return it != sorted.end() && piece(*it) == key ? *it : -1;
  }

  int load(const char* path, const Header* parent = nullptr) {
    int status = file.open_file(path);
    if (status) return status;
    std::memcpy(&h, file.data, sizeof(h));
    if (std::memcmp(h.magic, parent ? "SYNR" : "SYNM", 4) || h.bytes != file.size ||
        (parent ? (h.vocab < V || h.vocab > 131072) : h.vocab != V) ||
        h.limit > 2048 || h.limit == 0 || !(h.eps > 0 && h.eps <= .1) ||
        !(h.theta >= 1 && h.theta <= 1.e8) || !std::isfinite(h.bias) ||
        (h.bits != 4 && h.bits != 8) || h.language_layers > h.layers ||
        ((h.version == 3) != (h.language_layers != 0))) return SYM_FORMAT;
    if (h.aligned()) {
      if (h.d != 1024 || h.stride || !h.layers || h.layers > 28 || !h.kv_heads ||
          h.kv_heads > 8 || h.heads != 2*h.kv_heads || !h.shared || h.shared > 3072 ||
          h.response > 1024 || h.response % 32 || h.shared % 32 || h.expert % 32 || h.shared + uint64_t(h.expert)*h.routed > 3072 ||
          !((!h.routed && !h.top_k && !h.expert) ||
            (h.routed == E && h.top_k == 2 && h.expert))) return SYM_FORMAT;
    } else if ((h.version != 1 && h.version != 3) || h.response || h.routed != E || h.top_k != 2 || h.kv_heads != 2 ||
               h.heads != h.d / HD || h.shared != h.d || h.stride != 3 ||
               !((h.d == 384 && h.layers == 12 && h.expert == 256) ||
                 (h.d == 512 && h.layers == 14 && h.expert == 384))) return SYM_FORMAT;
    Reader r{file, h.bits};
    if (parent) {
      auto* pair = r.take<uint8_t>(24);
      if (!r.ok || parent->d != 512 || !h.aligned() || h.enc_layers != 18 || h.limit != 2048 ||
          std::memcmp(pair, parent->pair, 16)) return SYM_FORMAT;
      std::memcpy(&primary_rows,pair+16,4);
      // Older maps zero-fill this part of the aligned metadata block.
      float adjustment;
      std::memcpy(&adjustment, pair+20, sizeof(adjustment));
      margin_scale = 1.f + adjustment;
      if (!(margin_scale >= .25f && margin_scale <= 4.f)) return SYM_FORMAT;
      if (primary_rows && ((primary_rows != V && !bilingual()) || h.vocab <= primary_rows)) return SYM_FORMAT;
      offsets = r.take<uint32_t>(h.vocab+1);
      if (!r.ok || offsets[0] || offsets[32] || offsets[h.vocab] > 32*h.vocab) return SYM_FORMAT;
      for (uint32_t i = 32; i < h.vocab; ++i)
        if (offsets[i+1] <= offsets[i] || offsets[i+1]-offsets[i] > 32) return SYM_FORMAT;
      paths = r.take<uint16_t>(offsets[h.vocab]);
      if (!r.ok) return SYM_FORMAT;
      for (uint32_t i = 0; i < offsets[h.vocab]; ++i)
        if (paths[i] < 32 || paths[i] >= 22088) return SYM_FORMAT;
    } else {
      offsets = r.take<uint32_t>(V + 1);
      if (!r.ok || offsets[0] || offsets[V] > (1u << 20)) return SYM_FORMAT;
      blob = r.take<char>(offsets[V]);
      output = r.take<uint8_t>(V);
      if (h.aligned()) costs = r.take<uint32_t>(22088 - 32);
    }
    embed = r.matrix(h.vocab, h.d, true);
    final_norm = r.take<float>(h.d);
    layers.resize(h.layers);
    for (uint32_t i = 0; i < h.layers; ++i) layers[i].read(r, h, i);
    if (parent && h.step) {
      // A learned residual is relative to the calibrated grid. Refitting it
      // onto that grid would round most of the correction back to zero.
      auto* meta = r.take<uint32_t>(2);
      if (!r.ok || !meta[1] || meta[1] > 32) return SYM_FORMAT;
      long_only = !std::memcmp(meta,"SYRL",4);
      if (long_only ? !bilingual() : std::memcmp(meta,"SYRA",4) != 0) return SYM_FORMAT;
      for (auto& layer : layers) {
        layer.rank = meta[1];
        layer.dq.read(r,layer.q,layer.rank);
        layer.dv.read(r,layer.v,layer.rank);
      }
    }
    if (!r.ok || r.offset != file.size) return SYM_FORMAT;
    if (parent) return SYM_OK;
    sorted.reserve(V);
    for (uint32_t i = 0; i < V; ++i) {
      if (offsets[i] > offsets[i+1] || offsets[i+1] > offsets[V]) return SYM_FORMAT;
      auto s = piece(i);
      if (i < 288 || i >= (h.aligned() ? 22088u : 23288u) || s.empty() || s.starts_with("<unused_")) continue;
      if (s.size() > 128) return SYM_FORMAT;
      sorted.push_back(i);
      if (h.aligned() || uint8_t(s[0]) < 128) max_ascii = std::max(max_ascii, static_cast<uint32_t>(s.size()));
    }
    std::sort(sorted.begin(), sorted.end(), [&](uint16_t a, uint16_t b) { return piece(a) < piece(b); });
    return SYM_OK;
  }
};

struct ReadingEvidence {
  uint32_t rows;
  bool english = false;
  uint32_t count = 0, ambiguous = 0;
  float margin = 0.f, mandarin = 0.f;
  std::vector<float>* margins = nullptr;
  bool long_mandarin = false;
};

struct MandarinBranch {
  sym_model model;
  std::unique_ptr<Acoustic> encoder;
};

struct RankedRecording {
  std::vector<ctc::Frame> frames;
  ctc::Tokens ids;
};

struct SyllablePrior {
  Mapped file;
  const uint16_t *index = nullptr, *phones = nullptr;
  const int8_t* lift = nullptr;
  uint32_t classes = 0;

  int open(const char* path, const Header& keyboard) {
    if (int rc = file.open_file(path)) return rc;
    auto* h = reinterpret_cast<const uint32_t*>(file.data);
    uint32_t rows = h[4];
    classes = h[5];
    if (std::memcmp(h, "SYLA", 4) || h[1] != 1 || h[2] != V || h[3] != keyboard.d ||
        keyboard.vocab != V || keyboard.aligned() || !rows || rows > V || !classes || classes > 512)
      return SYM_FORMAT;
    Reader r{file, 0};
    index = r.take<uint16_t>(V);
    phones = r.take<uint16_t>(rows);
    lift = r.take<int8_t>(size_t(rows)*2*classes);
    if (!r.ok || r.offset != file.size || *std::max_element(index, index+V) >= rows ||
        *std::max_element(phones, phones+rows) >= classes) return SYM_FORMAT;
    return SYM_OK;
  }

  // Estimate the first two sounds left in the input, not future Han
  // spellings. The prior expires as soon as that prefix is expanded.
  float credit(const sym_model& model, const SpellingGraph& graph, uint32_t id, WordArc arc) const {
    const auto* row = lift + size_t(index[id])*2*classes;
    float score = 0.f;
    for (unsigned j = 0; j < 2; ++j) {
      if (arc.remaining.empty()) {
        auto* next = graph.best[arc.pos][SpellingGraph::bucket(arc.cost)];
        if (!next) break;
        arc.pos = next->pos;
        arc.cost += next->cost;
        arc.remaining = next->remaining;
      }
      if (arc.remaining.size() < 3) break;
      int token = model.find(arc.remaining.substr(0, 3));
      if (token < 0 || !phones[index[token]]) break;
      score += (j ? .5f : 1.f)*row[j*classes+phones[index[token]]];
      arc.remaining.remove_prefix(3);
    }
    return score*(.85f/16.f);
  }
};

struct sym_context {
  const sym_model* m;
  uint32_t capacity, length = 0;
  // A composition branch lives only inside sym_compose. Its caller retains
  // the fixed prompt, so the beam stores only the newly typed positions.
  const sym_context* history;
  uint32_t history_size() const { return history ? history->length : 0; }
  uint32_t stride() const { return capacity - history_size(); }
  KVPages<HD> cache;
  std::unique_ptr<float[]> states;
  bool response = true;
  KVPages<128> compact, dictation;
  std::vector<float> key, value;
  std::vector<float> x, tmp, z, q, attn, gate, logits, period, cos, sin;
  QuantScratch scratch;
#ifdef SONGYAN_KEYBOARD_ONLY
  static constexpr Acoustic* speech = nullptr;
  bool apply_delta() const { return !m->long_only; }
#else
  std::unique_ptr<Acoustic> audio;
  std::unique_ptr<MandarinBranch> mandarin;
  ReadingEvidence* reading = nullptr;
  bool apply_delta() const {
    return !m->long_only || (reading && reading->long_mandarin);
  }
  std::unique_ptr<PhraseIndex> phrase_index;
  std::unique_ptr<RankedRecording> ranked;
  // Beam paths run sequentially and borrow one recording from the caller.
  Acoustic* speech = nullptr;
  uint32_t audio_samples = 0;
#endif
  std::unique_ptr<SyllablePrior> syllable_prior;
  std::unique_ptr<KeyEncoder> keystrokes;
  std::unique_ptr<ComposeMemo> composition;
#ifdef SONGYAN_SPELLING_TRAINING
  // Observe the real beam and route. A separate replay with a forced
  // language would give the evaluator candidates the user never had.
  using Observer = void (*)(int, uint32_t, const char*, size_t, float);
  Observer observe = nullptr;
  void transcript(int kind, const ctc::Tokens& ids) const {
    if (!observe) return;
    std::string text;
    for (auto id : ids) text.append(m->piece(id));
    observe(kind, 0, text.data(), text.size(), 0);
  }
#endif
  std::vector<uint32_t> prefix, prompt;

  sym_context(const sym_model* model, uint32_t cap, const sym_context* base = nullptr)
      : m(model), capacity(cap), history(base),
        states(new float[size_t(cap) * m->h.d]), x(m->h.d), tmp(m->h.d),
        z(std::max(m->h.d, m->h.heads*m->h.head_dim())), q(m->h.heads*m->h.head_dim()),
        attn(size_t(cap)*m->h.kv_heads),
        gate(2*std::max({m->h.shared, m->h.expert, m->h.response})), logits(m->h.vocab),
        period(m->h.head_dim()/2), cos(m->h.head_dim()/2), sin(m->h.head_dim()/2),
        prefix(cap), prompt(cap) {
    const uint32_t dim = m->h.head_dim();
    for (uint32_t j = 0; j < dim/2; ++j) period[j] = std::pow(m->h.theta, 2.f*j/dim);
    if (m->h.aligned()) {
      // Only populated positions touch physical memory. Dictation gets its own
      // allocation so its prefix can be released as soon as the microphone closes.
      compact.resize(cache_count());
    } else {
      cache.resize(cache_count());
    }
    key.resize(m->h.kv_heads*dim);
    value.resize(key.size());
    scratch.q.resize(m->h.d);
  }

  size_t cache_count() const { return size_t(stride())*m->h.layers*m->h.kv_heads; }
  PackedKV<HD>& column(size_t head, uint32_t pos) {
    return cache[head*stride() + (pos-history_size())];
  }
  PackedKV<128>* packed() { return dictation.empty() ? compact.data() : dictation.data(); }
  const PackedKV<128>* packed() const { return dictation.empty() ? compact.data() : dictation.data(); }

  void fork_path(const sym_context& parent) {
#ifndef SONGYAN_KEYBOARD_ONLY
    speech = parent.speech;
#endif
    response = parent.response;
    length = parent.length;
    // The first child needs only the root's last hidden state. Subsequent
    // siblings have the same prompt and diverge inside the local suffix.
    if (const auto n = length-history_size()) {
      for (size_t i = 0; i < m->h.layers*m->h.kv_heads; ++i) {
        if (m->h.aligned())
          std::copy_n(parent.packed()+i*parent.stride(), n, packed()+i*stride());
        else
          std::copy_n(parent.cache.data()+i*parent.stride(), n, cache.data()+i*stride());
      }
    }
    const auto index = (length-1)*m->h.d;
    std::copy_n(parent.states.get() + index, m->h.d, states.get() + index);
  }

  void heads(float* a, const float* weight, uint32_t n, const float* c, const float* s) const {
    const uint32_t dim = m->h.head_dim();
    for (uint32_t h = 0; h < n; ++h, a += dim) {
      norm(a, weight, a, dim, m->h.eps);
      for (uint32_t j = 0; j < dim/2; ++j) {
        float u = a[j], v = a[j+dim/2];
        a[j] = u*c[j] - v*s[j];
        a[j+dim/2] = v*c[j] + u*s[j];
      }
    }
  }

  template<uint32_t Dim>
  void attention(PackedKV<Dim>* past, const Layer& layer, uint32_t i, uint32_t pos,
                 float* query_row, float* k, const float* v, float* out,
                 const float* c, const float* s, uint32_t first, uint32_t last) {
    constexpr float scale = Dim == 128 ? .08838834764831845f : .125f;
    const auto& h = m->h;
    const auto shared = history_size();
    const auto local = pos-shared;
    const uint32_t group = h.heads/h.kv_heads;
    float* scores = attn.data() + size_t(first)*capacity;
    for (uint32_t a = first; a < last; ++a) {
      heads(k+Dim*a, layer.kn, 1, c, s);
      heads(query_row+group*a*Dim, layer.qn, group, c, s);
      const size_t head = i*h.kv_heads+a;
      auto* suffix = past + head*stride();
      const PackedKV<Dim>* prompt_kv = nullptr;
      if (history) {
        if constexpr (Dim == HD) prompt_kv = history->cache.data() + head*history->stride();
        else prompt_kv = history->packed() + head*history->stride();
      }
      suffix[local].key.store(k+Dim*a);
      suffix[local].value.store(v+Dim*a);
      for (uint32_t b = 0; b < group; ++b) {
        const auto start = (group*a+b)*Dim;
        const songyan::QuantQuery<Dim> query(query_row+start);
        for (uint32_t j = 0; j < shared; ++j)
          scores[j] = prompt_kv[j].key.dot(query) * scale;
        for (uint32_t j = 0; j <= local; ++j)
          scores[shared+j] = suffix[j].key.dot(query) * scale;
        softmax(scores, pos+1);
        auto* o = out+start;
        std::fill_n(o, Dim, 0.f);
        for (uint32_t j = 0; j < shared; ++j) prompt_kv[j].value.accumulate(o, scores[j]);
        for (uint32_t j = 0; j <= local; ++j) suffix[j].value.accumulate(o, scores[shared+j]);
      }
    }
  }

  void self_attention(const Layer& layer, uint32_t i, uint32_t pos) {
    const auto& h = m->h;
    norm(x.data(), layer.attn, z.data(), h.d, h.eps);
    scratch.multiply(layer.q, z.data(), q.data());
    scratch.multiply(layer.k, z.data(), key.data());
    scratch.multiply(layer.v, z.data(), value.data());
    if (layer.rank && apply_delta()) {
      layer.dq.add(layer.q, layer.rank, z.data(), q.data());
      layer.dv.add(layer.v, layer.rank, z.data(), value.data());
    }
    auto run = [&](uint32_t first, uint32_t last) {
      if (h.aligned())
        attention(packed(), layer, i, pos, q.data(), key.data(), value.data(), z.data(),
                  cos.data(), sin.data(), first, last);
      else
        attention(cache.data(), layer, i, pos, q.data(), key.data(), value.data(), z.data(),
                  cos.data(), sin.data(), first, last);
    };
    if (pos + 1 < 128) run(0, h.kv_heads);
    else songyan::parallel_chunks(h.kv_heads, h.kv_heads >= 4 ? 2u : 1u, run);
    scratch.multiply(layer.o, z.data(), tmp.data());
    add(x.data(), tmp.data(), 1.f, h.d);
  }

  void experts(const Layer& l) {
    const auto& h = m->h;
    norm(x.data(), l.ffn, z.data(), h.d, h.eps);
    scratch.multiply(l.gate, z.data(), gate.data());
    scratch.multiply(l.up, z.data(), gate.data()+h.shared);
    swiglu(gate.data(), gate.data()+h.shared, h.shared);
    scratch.multiply(l.down, gate.data(), tmp.data());
    add(x.data(), tmp.data(), 1.f, h.d);
    if (h.response && response) {
      scratch.multiply(l.text_gate, z.data(), gate.data());
      scratch.multiply(l.text_up, z.data(), gate.data()+h.response);
      swiglu(gate.data(), gate.data()+h.response, h.response);
      scratch.multiply(l.text_down, gate.data(), tmp.data());
      add(x.data(), tmp.data(), 1.f, h.d);
    }
    if (h.routed) routed(l, z.data(), x.data());
  }

  struct Route {
    int expert[2];
    float weight[2];
  };

  Route route_token(const Layer& l, const float* input) const {
    const auto& h = m->h;
    float p[E];
    for (uint32_t j = 0; j < E; ++j) p[j] = dot(input, l.router + j*h.d, h.d);
    if (l.language_gate) {
      float mass[3];
      for (uint32_t k = 0; k < 3; ++k) mass[k] = dot(input, l.language_gate + k*h.d, h.d);
      softmax(mass, 3);
      for (uint32_t j = 0; j < E; ++j) {
        float delta = 0;
        for (uint32_t k = 0; k < 3; ++k)
          delta += (mass[k] - 1.f/3.f) * dot(input, l.language_gate + (3+k*E+j)*h.d, h.d);
        p[j] += delta;
      }
    }
    softmax(p, E);
    // The balancing bias affects selection only.
    auto better = [&](int i, int j) { return p[i]+l.bias[i] > p[j]+l.bias[j]; };
    int a = 0, b = 1;
    if (better(b, a)) std::swap(a, b);
    for (int i = 2; i < int(E); ++i) {
      if (better(i, a)) { b = a; a = i; }
      else if (better(i, b)) b = i;
    }
    const float denom = std::max(p[a]+p[b], 1.e-12f);
    const float scale = h.aligned() ? 2.f : 1.f;
    return {{a, b}, {scale*p[a]/denom, scale*p[b]/denom}};
  }

  void routed(const Layer& l, const float* input, float* out) {
    const auto& h = m->h;
    const auto r = route_token(l, input);
    for (int k = 0; k < 2; ++k) {
      scratch.multiply(l.expert_gu[r.expert[k]], input, gate.data());
      swiglu(gate.data(), gate.data()+h.expert, h.expert);
      scratch.multiply(l.expert_down[r.expert[k]], gate.data(), tmp.data());
      add(out, tmp.data(), r.weight[k], h.d);
    }
  }

  void append(uint32_t id) {
    const auto& h = m->h;
    const int8_t* emb = reinterpret_cast<const int8_t*>(m->embed.data) + id*h.d;
    for (uint32_t j = 0; j < h.d; ++j) x[j] = emb[j] * m->embed.scales[id];
    advance(id);
  }

  void angles(uint32_t pos, float* c, float* s) const {
    const uint32_t half = m->h.head_dim()/2;
    for (uint32_t j = 0; j < half; ++j) {
      const float phase = pos / period[j];
      c[j] = std::cos(phase);
      s[j] = std::sin(phase);
    }
  }
  void angles(uint32_t pos) { angles(pos, cos.data(), sin.data()); }

  void advance(uint32_t id) {
    const auto& h = m->h;
    angles(length);
    for (uint32_t i = 0; i < h.layers; ++i) {
      self_attention(m->layers[i], i, length);
      if (speech && h.stride && i % h.stride == 0) speech->cross(i, x.data());
      experts(m->layers[i]);
    }
    norm(x.data(), m->final_norm, states.get() + length*h.d, h.d, h.eps);
    prefix[length++] = id;
  }

  void audio_prefix(const float* features, uint32_t count) {
    // Reuse each weight tile over a short block without changing causal order.
    const auto& h = m->h;
    constexpr uint32_t tile = 32;
    const uint32_t d = h.d, qdim = h.heads*128, kv = h.kv_heads*128;
    Floats block(tile*d), residual(tile*d), scaled(tile*std::max(d, qdim));
    Floats queries(tile*qdim), keys(tile*kv), values(tile*kv);
    Floats gates(tile*h.shared), ups(tile*h.shared);
    Floats moe_in(h.routed ? tile*d : 0), moe_gu(h.routed ? tile*2*h.expert : 0);
    float tile_cos[tile][64], tile_sin[tile][64];
    QuantScratch local;
    for (uint32_t start = 0; start < count; start += tile) {
      const uint32_t n = std::min(tile, count-start);
      std::copy_n(features+start*d, n*d, block.data());
      for (uint32_t t = 0; t < n; ++t) angles(length+t, tile_cos[t], tile_sin[t]);
      for (uint32_t i = 0; i < h.layers; ++i) {
        const auto& l = m->layers[i];
        for (uint32_t t = 0; t < n; ++t)
          norm(block.data()+t*d, l.attn, scaled.data()+t*d, d, h.eps);
        local.prefill(l.q, scaled.data(), queries.data(), n);
        local.prefill(l.k, scaled.data(), keys.data(), n);
        local.prefill(l.v, scaled.data(), values.data(), n);
        if (l.rank && apply_delta()) for (uint32_t t = 0; t < n; ++t) {
          l.dq.add(l.q, l.rank, scaled.data()+t*d, queries.data()+t*qdim);
          l.dv.add(l.v, l.rank, scaled.data()+t*d, values.data()+t*kv);
        }
        auto attend = [&](uint32_t first, uint32_t last) {
          for (uint32_t t = 0; t < n; ++t)
            attention(packed(), l, i, length+t, queries.data()+t*qdim,
                      keys.data()+t*kv, values.data()+t*kv, scaled.data()+t*qdim,
                      tile_cos[t], tile_sin[t], first, last);
        };
        if (n*(length+n) < 128) attend(0, h.kv_heads);
        else songyan::parallel_chunks(h.kv_heads, h.kv_heads >= 4 ? 2u : 1u, attend);
        local.prefill(l.o, scaled.data(), residual.data(), n);
        add(block.data(), residual.data(), 1.f, n*d);
        for (uint32_t t = 0; t < n; ++t)
          norm(block.data()+t*d, l.ffn, scaled.data()+t*d, d, h.eps);
        local.prefill(l.gate, scaled.data(), gates.data(), n);
        local.prefill(l.up, scaled.data(), ups.data(), n);
        swiglu(gates.data(), ups.data(), n*h.shared);
        local.prefill(l.down, gates.data(), residual.data(), n);
        add(block.data(), residual.data(), 1.f, n*d);
        if (h.routed) {
          uint8_t expert_tokens[E][tile];
          float expert_weights[E][tile];
          uint32_t expert_counts[E]{};
          for (uint32_t t = 0; t < n; ++t) {
            const auto r = route_token(l, scaled.data()+size_t(t)*d);
            for (int k = 0; k < 2; ++k) {
              const int e = r.expert[k];
              const uint32_t idx = expert_counts[e]++;
              expert_tokens[e][idx] = uint8_t(t);
              expert_weights[e][idx] = r.weight[k];
            }
          }
          for (uint32_t e = 0; e < E; ++e) {
            const uint32_t m_count = expert_counts[e];
            if (!m_count) continue;
            for (uint32_t k = 0; k < m_count; ++k)
              std::copy_n(scaled.data()+size_t(expert_tokens[e][k])*d, d,
                          moe_in.data()+size_t(k)*d);
            local.prefill(l.expert_gu[e], moe_in.data(), moe_gu.data(), m_count);
            for (uint32_t k = 0; k < m_count; ++k) {
              float* row = moe_gu.data()+size_t(k)*2*h.expert;
              swiglu(row, row+h.expert, h.expert);
              if (k) std::copy_n(row, h.expert, moe_gu.data()+size_t(k)*h.expert);
            }
            local.prefill(l.expert_down[e], moe_gu.data(), residual.data(), m_count);
            for (uint32_t k = 0; k < m_count; ++k)
              add(block.data()+size_t(expert_tokens[e][k])*d,
                  residual.data()+size_t(k)*d, expert_weights[e][k], d);
          }
        }
      }
      for (uint32_t t = 0; t < n; ++t) {
        norm(block.data()+t*d, m->final_norm, states.get()+length*d, d, h.eps);
        prefix[length++] = 0;
      }
    }
  }

  void partition(float& high, float& logsum) const {
    high = *std::max_element(logits.begin(), logits.end());
    float sum = 0;
    for (float s : logits) sum += std::exp(s-high);
    logsum = std::log(sum);
  }

  float log_probability(uint32_t id) const {
    float high, logsum;
    partition(high, logsum);
    return logits[id]-high-logsum;
  }

  float score_token(uint32_t id, bool normalize) {
    if (normalize) {
      sym_logits(this, logits.data(), V);
      return log_probability(id);
    }
    auto d = m->h.d;
    const float* y = states.get() + (length-1)*d;
    const int8_t* w = reinterpret_cast<const int8_t*>(m->embed.data) + id*d;
    float v = 0.f;
    for (uint32_t j = 0; j < d; ++j) v += y[j] * w[j];
    return v*m->embed.scales[id] + m->h.bias;
  }
};


int sym_open(const char* path, sym_model** out) {
  if (!path || !out) return SYM_INVALID;
  *out = nullptr;
  try {
    auto m = std::make_unique<sym_model>();
    int status = m->load(path);
    if (status) return status;
    *out = m.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
void sym_close(sym_model* m) { delete m; }
int sym_create(const sym_model* m, uint32_t max_tokens, sym_context** out) {
  if (!m || !out) return SYM_INVALID;
  *out = nullptr;
  if (!max_tokens || max_tokens > m->h.limit) return SYM_LIMIT;
  try {
    *out = new sym_context(m, max_tokens);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
void sym_free(sym_context* ctx) { delete ctx; }

static int encode_text(const sym_model* m, const char* bytes, size_t len, uint32_t* ids, size_t cap, bool keys) {
  if (!m || !bytes || len > (1u << 24)) return SYM_INVALID;
  if (m->costs) {
    struct Choice { uint64_t cost = UINT64_MAX; uint32_t start = 0, id = 0; };
    try {
      std::vector<Choice> best(len+1);
      best[0].cost = 0;
      const std::string_view s(bytes, len);
      for (uint32_t i = 0; i < len; ++i) {
        const auto end = std::min<size_t>(len, i+m->max_ascii);
        for (size_t j = i+1; j <= end; ++j) {
          int id = j == i+1 ? 32+uint8_t(s[i]) : m->find(s.substr(i, j-i));
          if (id < 0) continue;
          uint64_t cost = best[i].cost + m->costs[id-32];
          if (cost < best[j].cost) best[j] = {cost, i, uint32_t(id)};
        }
      }
      size_t count = 0;
      for (size_t i = len; i; i = best[i].start) ++count;
      if (ids) {
        if (count > cap) return SYM_LIMIT;
        size_t n = count;
        for (size_t i = len; i; i = best[i].start) ids[--n] = best[i].id;
      }
      return int(count);
    } catch (const std::bad_alloc&) { return SYM_MEMORY; }
  }
  size_t n = 0;
  auto emit = [&](int id) {
    if (ids && n < cap) ids[n] = id;
    ++n;
  };
  auto s = std::string_view(bytes, len);
  while (!s.empty()) {
    const uint8_t c = uint8_t(s[0]);
    if (c < 128) {
      size_t w = std::min<size_t>(m->max_ascii, s.size());
      int id = -1;
      for (; w; --w) {
        id = m->find(s.substr(0, w));
        if (id >= 0 && !(keys && (m->output[id] & 2))) break;
      }
      emit(w ? id : c+32);
      s.remove_prefix(w ? w : 1);
    } else {
      size_t w = c < 0xc0 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
      w = std::min(w, s.size());
      int id = m->find(s.substr(0, w));
      if (id >= 0) emit(id);
      else for (size_t j = 0; j < w; ++j) emit(32 + uint8_t(s[j]));
      s.remove_prefix(w);
    }
  }
  return ids && n > cap ? int(SYM_LIMIT) : int(n);
}
int sym_encode(const sym_model* m, const char* bytes, size_t len, uint32_t* ids, size_t cap) {
  return encode_text(m, bytes, len, ids, cap, false);
}

int sym_decode(const sym_model* m, const uint32_t* ids, size_t n, char* bytes, size_t cap) {
  if (!m || !ids || n > (1u << 22)) return SYM_INVALID;
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (ids[i] >= V) return SYM_INVALID;
    if (ids[i] < 32 || ids[i] >= 22088) continue;
    auto p = m->piece(ids[i]);
    if (bytes) {
      if (p.size() > cap-total) return SYM_LIMIT;
      std::memcpy(bytes+total, p.data(), p.size());
    }
    total += p.size();
    if (total > INT32_MAX) return SYM_LIMIT;
  }
  return int(total);
}
int sym_forward(sym_context* c, uint32_t pos, const uint32_t* ids, uint32_t n) {
  if (!c || !ids || pos > c->length) return SYM_INVALID;
  if (n > c->capacity-pos) return SYM_LIMIT;
  for (uint32_t i = 0; i < n; ++i) if (ids[i] >= V) return SYM_INVALID;
  c->composition.reset();
  c->length = pos;
  for (uint32_t i = 0; i < n; ++i) c->append(ids[i]);
  return SYM_OK;
}
int sym_begin_keys(sym_context* c, int layout, const char* keys, size_t len) {
  if (!c || !keys || (layout != SYM_PINYIN && layout != SYM_FLYPY)) return SYM_INVALID;
  if (c->capacity < 5) return SYM_LIMIT;
  auto* p = c->prompt.data();
  int n;
  if (c->m->h.aligned()) {
    if (len > c->capacity-5) return SYM_LIMIT;
    n = int(len);
    for (int i = 0; i < n; ++i) p[4+i] = 32+uint8_t(keys[i]);
  } else {
    n = encode_text(c->m, keys, len, p+4, c->capacity-5, true);
    if (n < 0) return n;
  }
  p[0] = 1; p[1] = 16; p[2] = 17; p[3] = uint32_t(layout); p[4+n] = 20;
#ifndef SONGYAN_KEYBOARD_ONLY
  if (c->speech) sym_clear_audio(c);
#endif
  c->composition.reset();
  // A new key can change the last ASCII token. Only reuse the common token prefix.
  uint32_t same = 0, count = uint32_t(n)+5;
  while (same < count && same < c->length && p[same] == c->prefix[same]) ++same;
  c->length = same;
  while (c->length < count) c->append(p[c->length]);
  return int(count);
}

int sym_score(sym_context* c, uint32_t prefix, const uint32_t* ids, uint32_t n,
              int normalize, float* score) {
  if (!c || !score || !ids || !prefix || prefix > c->length) return SYM_INVALID;
  if (n > c->capacity-prefix+1) return SYM_LIMIT;
  for (uint32_t i = 0; i < n; ++i) if (ids[i] >= V) return SYM_INVALID;
  c->length = prefix;
  *score = 0;
  for (uint32_t i = 0; i < n; ++i) {
    *score += c->score_token(ids[i], normalize != 0);
    if (i+1 < n) c->append(ids[i]);
  }
  return SYM_OK;
}
int sym_logits(sym_context* c, float* scores, uint32_t count) {
  if (!c || !scores || !c->length || count != c->m->h.vocab) return SYM_INVALID;
  c->scratch.multiply(c->m->embed, c->states.get() + (c->length-1)*c->m->h.d, scores);
  for (uint32_t i = 0; i < count; ++i) scores[i] += c->m->h.bias;
  return SYM_OK;
}
int sym_next(sym_context* c, uint32_t* id) {
  if (!c || !id || !c->length) return SYM_INVALID;
  sym_logits(c, c->logits.data(), c->m->h.vocab);
  uint32_t best = 2;
  for (uint32_t i = 0; i < V; ++i)
    if ((c->m->output[i] & 1) && c->logits[i] > c->logits[best]) best = i;
  *id = best;
  return SYM_OK;
}

int sym_generate(sym_context* c, uint32_t* ids, uint32_t limit, float* logp) {
  if (!c || !ids || !c->length || !limit) return SYM_INVALID;
  if (limit > c->capacity-c->length) return SYM_LIMIT;
  float total = 0.f;
  uint32_t n = 0;
  for (; n < limit; ++n) {
    uint32_t token;
    int rc = sym_next(c, &token);
    if (rc) return rc;
    if (logp) total += c->log_probability(token);
    if (token == 2) break;
    ids[n] = token;
    c->append(token);
  }
  if (logp) *logp = total;
  return int(n);
}

static void suppress_repeated_cycles(const uint32_t* ids, uint32_t n, float* logits) {
  for (uint32_t period = 1; period <= 12 && period*5 <= n; ++period) {
    if (std::equal(ids+n-5*period, ids+n-period, ids+n-4*period))
      logits[ids[n-period]] = -std::numeric_limits<float>::infinity();
  }
}

// Each distinct parent keeps one cache. Duplicate it only for siblings that
// survive pruning, and finish all copies before advancing any of the children.
static void fork_children(sym_context* const* parent, sym_context** child, uint32_t count,
                          sym_context* const* pool, uint32_t width) {
  bool used[4]{};
  for (uint32_t j = 0; j < count; ++j) {
    child[j] = nullptr;
    for (uint32_t k = 0; k < width; ++k) {
      if (!used[k] && pool[k] == parent[j]) {
        used[k] = true;
        child[j] = pool[k];
        break;
      }
    }
  }
  for (uint32_t j = 0; j < count; ++j) {
    if (child[j]) continue;
    for (uint32_t k = 0; k < width; ++k) {
      if (used[k]) continue;
      used[k] = true;
      child[j] = pool[k];
      child[j]->fork_path(*parent[j]);
      break;
    }
  }
}

static int search_paths(sym_context* c, uint32_t width, uint32_t limit, float margin,
                        uint32_t* ids, uint32_t row_stride, uint32_t* lengths, float* logps,
                        KeySearch* keys = nullptr) {
  struct Path {
    std::array<uint32_t, 512> ids{};
    uint32_t n = 0;
    bool done = false;
    float score = 0, logp = 0;
    sym_context* state = nullptr;
  };
  struct Child {
    uint32_t parent, id;
    float score, logp, rank;
  };
  try {
    std::array<std::unique_ptr<sym_context>, 4> storage;
    sym_context* pool[4] = {c};
    // The IME scores candidates from its original prompt after search. Speech
    // starts a new prompt per recording, so its first path can use the caller's cache.
    for (uint32_t i = c->speech ? 1 : 0; i < width; ++i) {
      storage[i] = std::make_unique<sym_context>(c->m, c->length + limit);
      pool[i] = storage[i].get();
    }
    Path live[4];
    live[0].state = c;
    uint32_t count = 1;
    for (uint32_t step = 0; step < limit; ++step) {
      Child children[16];
      uint32_t total = 0;
      for (uint32_t i = 0; i < count; ++i) {
        const auto& a = live[i];
        float penalty = std::pow((6.f+a.n)/6.f, .6f);
        if (a.done) {
          children[total++] = {i, 2, a.score, a.logp, a.score / penalty};
          continue;
        }
        auto& logits = a.state->logits;
        sym_logits(a.state, logits.data(), V);
        if (c->speech) suppress_repeated_cycles(a.ids.data(), a.n, logits.data());
        uint32_t best[4]{};
        float priority[4]{};
        uint32_t size = 0;
        if (keys) keys->begin_parent();
        for (uint32_t j = 0; j < V; ++j) {
          if (!(c->m->output[j] & 1) || (size == width && logits[j] <= priority[width-1])) continue;
          float value = logits[j];
          if (keys) {
            value -= keys->penalty(i, j);
            if (!std::isfinite(value) || (size == width && value <= priority[width-1])) continue;
          }
          uint32_t k = std::min(size, width-1);
          while (k && priority[k-1] < value) {
            best[k] = best[k-1];
            priority[k] = priority[k-1];
            --k;
          }
          priority[k] = value;
          best[k] = j;
          if (size < width) ++size;
        }
        float high = *std::max_element(logits.begin(), logits.end());
        float all = 0, legal = 0;
        for (uint32_t j = 0; j < V; ++j) {
          float v = std::exp(logits[j]-high);
          all += v;
          if (c->m->output[j] & 1) legal += v;
        }
        for (uint32_t j = 0; j < size; ++j) {
          float x = logits[best[j]] - high;
          float score = a.score + (priority[j] - high) - std::log(legal);
          float logp = a.logp + (x - std::log(all));
          children[total++] = {i, best[j], score, logp, score / penalty};
        }
      }
      if (!total) return SYM_FORMAT;
      count = std::min(width, total);
      std::partial_sort(children, children+count, children+total,
                        [](const Child& a, const Child& b) { return a.rank > b.rank; });
      if (margin > 0) {
        while (count > 1 && children[count-1].score < children[0].score - margin) --count;
      }
      Path next[4];
      sym_context* parent[4], *state[4];
      for (uint32_t j = 0; j < count; ++j) {
        next[j] = live[children[j].parent];
        parent[j] = next[j].state;
      }
      fork_children(parent, state, count, pool, width);
      for (uint32_t j = 0; j < count; ++j) next[j].state = state[j];
      bool complete = true;
      for (uint32_t j = 0; j < count; ++j) {
        auto& a = next[j];
        const Child& child = children[j];
        a.score = child.score;
        a.logp = child.logp;
        a.done = child.id == 2;
        if (!a.done) {
          if (keys) keys->advance(j, child.parent, child.id);
          a.ids[a.n++] = child.id;
          if (step+1 < limit) a.state->append(child.id);
          complete = false;
        }
        live[j] = a;
      }
      if (complete) break;
      if (keys) std::copy_n(keys->next, count, keys->live);
    }
    for (uint32_t j = 0; j < count; ++j) {
      lengths[j] = live[j].n;
      logps[j] = c->speech ? live[j].score : live[j].logp;
      std::copy_n(live[j].ids.data(), live[j].n, ids+j*row_stride);
    }
    return int(count);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_keyboard_beam(sym_context* c, uint32_t width, uint32_t limit, float margin,
                      uint32_t* ids, uint32_t* lengths, float* logps) {
  if (!c || !c->length || c->speech || !width || !limit || !ids || !lengths || !logps)
    return SYM_INVALID;
  if (margin < 0 || !std::isfinite(margin)) return SYM_INVALID;
  if (width > 4 || limit > 64 || c->length + limit > 256) return SYM_LIMIT;
  return search_paths(c, width, limit, margin, ids, limit, lengths, logps);
}

static bool lower_keys(std::string_view keys) {
  return !keys.empty() && std::all_of(keys.begin(), keys.end(), [](char x) { return 'a' <= x && x <= 'z'; });
}

int sym_create_readings(int layout, const sym_reading* entries, uint32_t count, sym_readings** out) {
  if (!entries || !count || !out || (layout != SYM_PINYIN && layout != SYM_FLYPY))
    return SYM_INVALID;
  try {
    auto table = std::make_unique<sym_readings>();
    table->layout = layout;
    table->offsets.resize(V+1);
    std::map<std::string, uint32_t> codes;
    for (uint32_t i = 0; i < count; ++i) {
      const auto& entry = entries[i];
      if (entry.token >= V || entry.token == 2 ||
          !std::memchr(entry.code, 0, sizeof(entry.code)) || !lower_keys(entry.code)) return SYM_INVALID;
      ++table->offsets[entry.token+1];
    }
    std::partial_sum(table->offsets.begin(), table->offsets.end(), table->offsets.begin());
    auto cursor = table->offsets;
    table->indices.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
      const auto& entry = entries[i];
      const auto [it, inserted] = codes.emplace(entry.code, uint32_t(codes.size()));
      if (inserted) table->codes.push_back(it->first);
      table->indices[cursor[entry.token]++] = it->second;
    }
    *out = table.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

void sym_free_readings(sym_readings* table) { delete table; }

int sym_match_keys(sym_context* c, const sym_readings* table, const char* keys, size_t len,
                   float cost, uint32_t width, uint32_t limit, float margin,
                   uint32_t* ids, uint32_t* lengths, float* logps) {
  if (!c || !table || !keys || !width || !limit || !ids || !lengths || !logps ||
      !std::isfinite(cost) || cost < 0 || !std::isfinite(margin) || margin < 0) return SYM_INVALID;
  if (width > 4 || limit > 64 || len > max_keys) return SYM_LIMIT;
  std::string_view raw(keys, len);
  if (!lower_keys(raw)) return SYM_INVALID;
  int prefix = sym_begin_keys(c, table->layout, keys, len);
  if (prefix < 0) return prefix;
  try {
    KeySearch search(*table, raw, cost);
    return search_paths(c, width, limit, margin, ids, limit, lengths, logps, &search);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_rank(sym_context* c, uint32_t prefix, const uint32_t* ids, uint32_t count,
             const uint32_t* offsets, uint32_t size, int normalize, float* scores) {
  if (!c || !scores || !ids || !offsets || !prefix || prefix > c->length || !size ||
      size > 4096 || offsets[0] || offsets[size] != count) return SYM_INVALID;
  for (uint32_t i = 0; i < size; ++i) {
    if (offsets[i+1] < offsets[i]) return SYM_INVALID;
    if (offsets[i+1]-offsets[i] > c->capacity-prefix+1) return SYM_LIMIT;
  }
  for (uint32_t i = 0; i < count; ++i) if (ids[i] >= V) return SYM_INVALID;

  try {
    std::vector<uint32_t> order(size);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return std::lexicographical_compare(ids+offsets[a], ids+offsets[a+1],
                                          ids+offsets[b], ids+offsets[b+1]);
    });
    // Every subtree is a contiguous range in lexical order. Score its next
    // tokens together, before a child overwrites the shared logit buffer.
    struct Branch { uint32_t start, stop, depth; float score; };
    std::vector<Branch> stack{{0, size, 0, 0.f}};
    auto length = [&](uint32_t i) { return offsets[order[i]+1]-offsets[order[i]]; };
    auto token = [&](uint32_t i, uint32_t j) { return ids[offsets[order[i]]+j]; };
    while (!stack.empty()) {
      const auto [start, stop, depth, score] = stack.back();
      stack.pop_back();
      uint32_t i = start;
      while (i < stop && length(i) == depth) scores[order[i++]] = score;
      if (i == stop) continue;
      // DFS retains the parent's KV prefix, including after a deeper sibling.
      c->length = prefix + depth;
      if (depth) {
        --c->length;
        c->append(token(i, depth-1));
      }
      float high = 0, logsum = 0;
      if (normalize) {
        sym_logits(c, c->logits.data(), c->m->h.vocab);
        c->partition(high, logsum);
      }
      while (i < stop) {
        const uint32_t id = token(i, depth), first = i++;
        while (i < stop && token(i, depth) == id) ++i;
        const float delta = normalize ? c->logits[id]-high-logsum : c->score_token(id, false);
        stack.push_back({first, i, depth+1, score+delta});
      }
    }
    c->length = prefix;
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_suggest(sym_context* c, uint32_t prefix, const sym_spelling* index,
                int layout, const char* keys, size_t len, const sym_spelling_ranker* ranker,
                int normalize, sym_spelling_candidate* out, uint32_t capacity) {
  if (!c || !ranker || !prefix || prefix > c->length || !out) return SYM_INVALID;
  try {
    if (capacity > 32) return SYM_LIMIT;
    std::vector<sym_spelling_candidate> options(capacity);
    int count = sym_spelling_search(index, layout, keys, len, options.data(), capacity);
    if (count <= 0) return count;
    std::vector<uint32_t> ids, offsets{0}, order(count);
    std::vector<float> scores(count), sizes(count);
    for (int i = 0; i < count; ++i) {
      const std::string_view text(options[i].text);
      sizes[i] = float(std::count_if(text.begin(), text.end(), [](unsigned char ch) {
        return (ch & 0xc0) != 0x80;
      }));
      if (!sizes[i]) return SYM_FORMAT;
      // Byte fallback bounds the maximum number of tokens.
      const uint32_t start = uint32_t(ids.size());
      ids.resize(start + text.size());
      int n = sym_encode(c->m, text.data(), text.size(), ids.data()+start, text.size());
      if (n < 0) return n;
      ids.resize(start+n);
      offsets.push_back(start+n);
    }
    int rc = sym_rank(c, prefix, ids.data(), uint32_t(ids.size()), offsets.data(),
                      uint32_t(count), normalize, scores.data());
    if (rc < 0) return rc;
    const auto& w = *ranker;
    const float edit = w.edit + w.scaled_edit/std::sqrt(float(len));
    for (int i = 0; i < count; ++i) {
      const float d = options[i].distance;
      scores[i] = scores[i]*(w.per_character/sizes[i]+w.total) + edit*d + w.exact*(d == 0)
                + w.log_rank*std::log1p(float(i)) + w.reciprocal_rank/(i+1) + w.first*(i == 0);
      if (!std::isfinite(scores[i])) return SYM_INVALID;
      order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return scores[i] > scores[j]; });
    for (int i = 0; i < count; ++i) out[i] = options[order[i]];
    return count;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

// Materialize only parents which have an outgoing character. Terminal
// hypotheses already have a score and will never read a new KV column.
static void compose_next(sym_context& ctx, ComposeMemo* memo,
                                 const std::string& text, uint32_t token,
                                 float& high, float& logsum) {
  auto* entry = memo ? &memo->lookup(text) : nullptr;
  const auto pos = ctx.length;
  const auto d = ctx.m->h.d;
  if (entry && entry->age) {
    if (token) {
      for (size_t i = 0; i < entry->last.size(); ++i)
        ctx.column(i,pos) = entry->last[i];
      std::copy_n(entry->hidden.data(), d, ctx.states.get()+size_t(pos)*d);
      ctx.prefix[ctx.length++] = token;
    }
    high = entry->high;
    logsum = entry->logsum;
    entry->age = ++memo->clock;
    // The normalizer is reusable even if the spelling now admits a new
    // continuation. Recover just its tied INT8 row instead of retaining V floats.
    std::fill(ctx.logits.begin(), ctx.logits.end(), std::numeric_limits<float>::lowest());
    return;
  }
  if (token) ctx.append(token);
  sym_logits(&ctx, ctx.logits.data(), V);
  ctx.partition(high, logsum);
  if (entry) {
    if (token) {
      entry->last.resize(ctx.m->h.layers*ctx.m->h.kv_heads);
      for (size_t i = 0; i < entry->last.size(); ++i)
        entry->last[i] = ctx.column(i,pos);
      auto* state = ctx.states.get()+size_t(pos)*d;
      entry->hidden.assign(state, state+d);
    }
    entry->high = high;
    entry->logsum = logsum;
    entry->age = ++memo->clock;
  }
}

static float compose_logit(sym_context& ctx, uint32_t id) {
  float& value = ctx.logits[id];
  if (value == std::numeric_limits<float>::lowest()) {
    auto row = ctx.m->embed;
    row.data += size_t(id)*row.cols;
    row.scales += id;
    row.rows = 1;
    ctx.scratch.multiply(row, ctx.states.get()+size_t(ctx.length-1)*row.cols, &value);
    value += ctx.m->h.bias;
  }
  return value;
}

int sym_attach_syllable_prior(sym_context* c, const char* path) {
  if (!c) return SYM_INVALID;
  if (!path) { c->syllable_prior.reset(); return SYM_OK; }
  try {
    auto next = std::make_unique<SyllablePrior>();
    if (int rc = next->open(path, c->m->h)) return rc;
    c->syllable_prior = std::move(next);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_attach_key_encoder(sym_context* c, const char* path, float weight) {
  if (!c || !std::isfinite(weight) || weight<0) return SYM_INVALID;
  if (!path) {
    c->keystrokes.reset();
    return SYM_OK;
  }
  try {
    auto model = std::make_unique<KeyEncoder>();
    if (int rc = model->open(path)) return rc;
    model->weight = weight;
    c->keystrokes = std::move(model);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_key_scores(const sym_context* c, int layout, const char* keys, size_t len,
                   const sym_phrase* phrases, size_t count, float* scores) {
  if (!c || !c->keystrokes || !keys || !len || !phrases || !count || !scores) return SYM_INVALID;
  if (len>max_keys || count>4096) return SYM_LIMIT;
  for (size_t i=0; i<count; ++i)
    if (!phrases[i].text || !phrases[i].size) return SYM_INVALID;
  try {
    KeyEvidence frame;
    if (int rc = c->keystrokes->encode(layout,{keys,len},frame)) return rc;
    for (size_t i=0; i<count; ++i)
      scores[i] = frame.align(0,uint32_t(len),{phrases[i].text,phrases[i].size});
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_compose(sym_context* c, const sym_spelling* index, int layout, const char* keys,
                size_t len, sym_spelling_candidate* out, uint32_t capacity) {
  if (!c || !c->length || c->speech || !index || !keys || !len || !out || !capacity) return SYM_INVALID;
  constexpr uint32_t width = 4;
  if (len > max_keys || capacity > width || c->length+len+2 > c->m->h.limit) return SYM_LIMIT;
  const std::string_view input(keys, len);
  struct Prefix {
    std::string text;
    std::vector<WordArc> states;
    float lm;
    sym_context* cache;
    uint32_t token;
  };
  struct Step {
    uint32_t source, id;
    float lm, score;
    WordArc arc;
  };
  struct Result { std::string text; float cost, score; };

  try {
    SpellingGraph graph;
    const auto* hint = c->syllable_prior.get();
    KeyEvidence frame;
    KeyHint lookahead;
    if (c->keystrokes && c->keystrokes->weight>0.f) {
      if (int rc = c->keystrokes->encode(layout,input,frame)) return rc;
      lookahead = [&](uint32_t a,uint32_t b,std::string_view word) {
        const float value = frame.align(a,b,word);
        return std::isfinite(value) ? c->keystrokes->weight*value : 0.f;
      };
    }
    int rc = graph.build(index, layout, input, hint != nullptr,lookahead);
    if (rc) return rc;
    if (!std::isfinite(graph.bound(0, 0))) return 0;
    std::unique_ptr<sym_context> storage[width];
    sym_context* pool[width]{};
    auto& memo = c->composition;
    if (!c->m->h.aligned() && (!memo || memo->prompt.size() != c->length ||
        !std::equal(memo->prompt.begin(), memo->prompt.end(), c->prefix.begin()))) {
      memo = std::make_unique<ComposeMemo>();
      memo->prompt.assign(c->prefix.begin(), c->prefix.begin()+c->length);
    }
    std::vector<Prefix> live{{"", {{0, 0, {}, 0}}, 0, c, 0}};
    std::vector<Step> steps;
    std::vector<Result> results;
    std::vector<Result> alternatives;
    float best_finished = -INFINITY;
    float best_output = -INFINITY;
    for (size_t depth = 0; !live.empty() && depth <= len+2; ++depth) {
      steps.clear();
      for (uint32_t j = 0; j < live.size(); ++j) {
        const auto& path = live[j];
        auto& ctx = *path.cache;
        bool scored = false;
        float high = 0, logsum = 0;
        auto emit = [&](WordArc arc) {
          const float prior = arc.score + graph.bound(arc.pos, arc.cost);
          if (!std::isfinite(prior)) return;
          if (arc.remaining.empty()) {
            // The key model guides pruning. The final score uses the same
            // language and dictionary terms as the original keyboard.
            const float score = prior - arc.lookahead + .6f*path.lm;
            results.push_back({path.text, arc.cost*.05f, score});
            best_finished = std::max(best_finished, prior + .6f*path.lm);
            best_output = std::max(best_output, score);
            return;
          }
          // The keyboard represents each common Han character with a single row.
          // Byte fallback is not a complete character and can't compete for one step.
          if (arc.remaining.size() < 3) return;
          const int id = ctx.m->find(arc.remaining.substr(0, 3));
          if (id < 0) return;
          if (!scored) {
            compose_next(ctx, memo.get(), path.text, path.token, high, logsum);
            scored = true;
          }
          arc.remaining.remove_prefix(3);
          const float lm = path.lm + compose_logit(ctx, id) - high - logsum + 5.f;
          const float credit = hint ? hint->credit(*c->m, graph, id, arc) : 0.f;
          steps.push_back({j, uint32_t(id), lm, prior+.6f*lm+credit, arc});
        };
        for (const auto& arc : path.states) {
          if (!arc.remaining.empty() || arc.pos == len) {
            emit(arc);
            continue;
          }
          for (const auto& word : graph.next[arc.pos]) {
            const uint32_t cost = arc.cost + word.cost;
            if (cost > 40) continue;
            if (word.score + graph.bound(word.pos, cost) < graph.bound(arc.pos, arc.cost)-13.f) continue;
            emit({word.pos, cost, word.remaining, arc.score+word.score, arc.lookahead+word.lookahead});
          }
        }
      }
      if (steps.empty() || depth == len+2) break;
      std::sort(steps.begin(), steps.end(), [](auto& a, auto& b) { return a.score > b.score; });
      const float ceiling = std::max(best_finished, steps.front().score);
      std::vector<Prefix> next;
      std::pair<uint32_t, uint32_t> ids[width];
      sym_context* parent[width], *state[width];
      uint32_t n = 0;
      for (const auto& step : steps) {
        if (step.score < ceiling-13.f) break;
        const auto id = std::pair(step.source, step.id);
        const uint32_t i = uint32_t(std::find(ids, ids+n, id) - ids);
        if (i == n) {
          if (n == width || step.score < ceiling-6.f) continue;
          if (!storage[i]) {
            storage[i] = std::make_unique<sym_context>(c->m, c->length+uint32_t(len)+2, c);
            pool[i] = storage[i].get();
          }
          ids[n++] = id;
          parent[i] = live[step.source].cache;
          auto text = live[step.source].text;
          text.append(c->m->piece(step.id));
          next.push_back({std::move(text), {}, step.lm, nullptr, step.id});
        }
        // A written prefix can arise from multiple word breaks. They need one
        // neural state, but each surviving spelling may permit a different suffix.
        auto& seen = next[i].states;
        if (seen.size() < 32 && !std::any_of(seen.begin(), seen.end(), [&](const auto& a) {
          return a.pos == step.arc.pos && a.cost == step.arc.cost && a.remaining == step.arc.remaining;
        })) seen.push_back(step.arc);
      }
      // A pruned prefix can still give a useful lower candidate. Finish it
      // from the dictionary without allocating another transformer state.
      if (hint && capacity > 1) {
        constexpr unsigned limit = 4*width;
        std::pair<uint32_t, uint32_t> tried[limit];
        unsigned seen = 0;
        for (const auto& step : steps) {
          const float gap = step.score-ceiling;
          if (seen == limit || gap < -13.f) break;
          auto id = std::pair(step.source, step.id);
          if (std::find(tried, tried+seen, id) != tried+seen) continue;
          tried[seen++] = id;
          if (seen <= n) continue;
          if (alternatives.size() == width && gap <= alternatives.back().score) break;
          auto arc = step.arc;
          auto text = live[step.source].text;
          text.append(c->m->piece(step.id));
          const auto predicted = text.size();
          text.append(arc.remaining);
          while (arc.pos < len) {
            auto word = graph.best[arc.pos][SpellingGraph::bucket(arc.cost)];
            text.append(word->remaining);
            arc.cost += word->cost;
            arc.pos = word->pos;
          }
          // Discount the part that has not been scored by the keyboard.
          const float estimate = gap - .2f*float((text.size()-predicted)/3);
          if (alternatives.size() == width && estimate <= alternatives.back().score) continue;
          bool supported = true;
          for (size_t i = predicted; i < text.size(); i += 3) {
            if (c->m->find(std::string_view(text).substr(i,3)) < 0) {
              supported = false;
              break;
            }
          }
          if (!supported) continue;
          auto duplicate = std::find_if(alternatives.begin(), alternatives.end(),
                                        [&](const auto& old) { return old.text == text; });
          if (duplicate != alternatives.end()) {
            if (estimate <= duplicate->score) continue;
            alternatives.erase(duplicate);
          }
          auto at = std::lower_bound(alternatives.begin(), alternatives.end(), estimate,
                                     [](const auto& prev, float val) { return prev.score > val; });
          alternatives.insert(at, Result{std::move(text), arc.cost*.05f, estimate});
          if (alternatives.size() > width) alternatives.pop_back();
        }
      }
      fork_children(parent, state, n, pool, n);
      for (uint32_t i = 0; i < n; ++i) next[i].cache = state[i];
      live.swap(next);
    }
    for (auto& candidate : alternatives) {
      if (candidate.score >= 0 || !std::isfinite(best_output)) continue;
      candidate.score += best_output;
      results.push_back(std::move(candidate));
    }
    std::sort(results.begin(), results.end(), [](auto& a, auto& b) { return a.score > b.score; });
    uint32_t count = 0;
    for (const auto& row : results) {
      if (count == capacity) break;
      if (std::any_of(out, out+count, [&](const auto& prev) { return prev.text == row.text; })) continue;
      if (row.text.size() >= sizeof(out[count].text)) return SYM_LIMIT;
      out[count].distance = row.cost;
      std::memcpy(out[count++].text, row.text.c_str(), row.text.size()+1);
    }
    return int(count);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

#ifndef SONGYAN_KEYBOARD_ONLY
int sym_attach_audio(sym_context* c, const char* path) {
  if (!c || !path) return SYM_INVALID;
  try {
    int result = open_acoustic(c->m->h, path, c->audio);
    if (!result) {
      c->mandarin.reset();
      c->composition.reset();
      c->ranked.reset();
      c->speech = nullptr;
      c->length = 0;
    }
    return result;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_attach_english(sym_context* c, const char* path) {
  if (!c || !path) return SYM_INVALID;
  auto* decoder = c->audio ? c->audio->frame_decoder() : nullptr;
  if (!decoder) return SYM_NO_AUDIO;
  try { return open_english(c->m->h, path, decoder->english); }
  catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_attach_mandarin(sym_context* c, const char* reader, const char* encoder) {
  if (!c || bool(reader) != bool(encoder)) return SYM_INVALID;
  if (!reader) {
    if (c->mandarin) c->audio->frame_decoder()->load_style(c->m->h, nullptr);
    c->mandarin.reset();
    return SYM_OK;
  }
  if (!c->audio || !c->audio->frame_decoder()) return SYM_NO_AUDIO;
  try {
    auto next = std::make_unique<MandarinBranch>();
    int rc = next->model.load(reader, &c->m->h);
    if (rc) return rc;
    rc = open_acoustic(next->model.h, encoder, next->encoder);
    if (rc) return rc;
    c->mandarin = std::move(next);
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_attach_mandarin_gate(sym_context* c, const char* path) {
  if (!c) return SYM_INVALID;
  if (!c->mandarin) return SYM_NO_AUDIO;
  try { return c->audio->frame_decoder()->load_style(c->m->h, path); }
  catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_attach_phrase_index(sym_context* c, const char* path) {
  if (!c) return SYM_INVALID;
  if (!path) { c->phrase_index.reset(); return SYM_OK; }
  try {
    auto next = std::make_unique<PhraseIndex>();
    int rc = next->open(path);
    if (!rc) c->phrase_index = std::move(next);
    return rc;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_review_transcript(const sym_context* c, const char* text, size_t bytes, uint32_t samples,
                          char* output, size_t capacity) {
  if (!c || !c->phrase_index || !text || !output) return SYM_INVALID;
  if (bytes > capacity || bytes > INT32_MAX) return SYM_LIMIT;
  try {
    std::string reviewed(text,bytes);
    c->phrase_index->correct(reviewed,samples);
    std::memcpy(output,reviewed.data(),bytes);
    return int(bytes);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

void sym_clear_audio(sym_context* c) {
  if (!c) return;
  c->composition.reset();
  c->ranked.reset();
  if (c->audio) c->audio->clear();
  KVPages<128>().swap(c->dictation);
  c->response = true;
  c->length = 0;
  c->speech = nullptr;
}

void sym_detach_audio(sym_context* c) {
  if (!c) return;
  sym_clear_audio(c);
  c->phrase_index.reset();
  c->mandarin.reset();
  c->audio.reset();
}

int sym_prepare_audio(sym_context* c, const float* pcm, uint32_t samples) {
  if (!c || !pcm) return SYM_INVALID;
  if (!c->audio) return SYM_NO_AUDIO;
  sym_clear_audio(c);
  if (samples < 400 || samples > 35u * 16000) return SYM_LIMIT;
  for (uint32_t i = 0; i < samples; ++i) if (!std::isfinite(pcm[i])) return SYM_INVALID;
  try {
    int status = c->audio->prepare(pcm, samples);
    c->speech = status == SYM_OK ? c->audio.get() : nullptr;
    if (c->speech) {
      c->audio_samples = samples;
      if (c->m->h.aligned()) {
        // The new recording invalidates the previous keyboard prefix.
        KVPages<128>(c->cache_count()).swap(c->compact);
        c->dictation.resize(c->cache_count());
      }
    }
    return status;
  } catch (const std::bad_alloc&) {
    sym_clear_audio(c);
    return SYM_MEMORY;
  }
}

int sym_prepare_audio_reviewed(sym_context* c, const float* pcm, uint32_t samples, int view) {
  int rc = sym_prepare_audio(c, pcm, samples);
  if (rc) return rc;
  auto* decoder = c->speech->frame_decoder();
  try {
    rc = decoder ? decoder->review(pcm, samples, view) : SYM_INVALID;
  } catch (const std::bad_alloc&) {
    rc = SYM_MEMORY;
  }
  if (rc) sym_clear_audio(c);
  return rc;
}

static int begin_speech(sym_context* c, const char* hotwords, size_t len, uint32_t limit) {
  if (!c->speech) return SYM_NO_AUDIO;
  if (c->m->h.aligned()) {
    uint32_t frames;
    const float* features = c->speech->projected(frames);
    // Include both pieces for Cantonese, the transcript tag, and the full reply budget.
    const uint32_t fixed = 3+6+frames+7+3;
    if (c->capacity < fixed+limit) return SYM_LIMIT;
    auto* p = c->prompt.data();
    int n = len ? sym_encode(c->m, hotwords, len, p, c->capacity-fixed-limit) : 0;
    if (n < 0) return n;
    c->length = 0;
    c->response = false;
    for (uint32_t id : {29, 21, 24}) c->append(id);
    for (int j = 0; j < n; ++j) c->append(p[j]);
    for (uint32_t id : {2, 24, 29, 22, 24, 6}) c->append(id);
    try {
      c->audio_prefix(features, frames);
    } catch (const std::bad_alloc&) { return SYM_MEMORY; }
    for (uint32_t id : {7, 2, 24, 29, 23, 24, 25}) c->append(id);
    // Language selection compares only control IDs. The tied projection has
    // one scalar bias, so it cancels in both argmax and normalization.
    auto controls = c->m->embed;
    controls.rows = 32;
    c->scratch.multiply(controls, c->states.get()+(c->length-1)*c->m->h.d, c->logits.data());
    uint32_t lang = 9;
    for (uint32_t id : {10, 11, 28}) if (c->logits[id] > c->logits[lang]) lang = id;
    if (c->reading && c->reading->english) {
      if (lang != 10) return 0;
    } else if (c->reading) {
      float denom = 0.f;
      for (uint32_t id : {9, 10, 11, 28}) denom += std::exp(c->logits[id]-c->logits[lang]);
      c->reading->mandarin = std::exp(c->logits[9]-c->logits[lang])/denom;
      if (c->reading->mandarin < .6f) return 0;
    }
    if (lang == 28) return 0;
    c->append(lang);
    if (lang == 11) c->append(27);
    c->response = true;
    c->append(26);
    return int(limit);
  }
  const uint32_t bound = 8 + (14*c->audio_samples+15999)/16000;
  const uint32_t budget = std::min(bound, limit);
  const uint32_t fixed = len ? 7 : 5;
  if (c->capacity < fixed + budget) return SYM_LIMIT;
  auto* p = c->prompt.data();
  uint32_t pos = 0;
  p[pos++] = 1;
  if (len) {
    p[pos++] = 4;
    int n = sym_encode(c->m, hotwords, len, p+pos, c->capacity-fixed-budget);
    if (n < 0) return n;
    pos += n;
    p[pos++] = 5;
  }
  p[pos++] = 6; p[pos++] = 8; p[pos++] = 7; p[pos++] = 20;
  const int rc = sym_forward(c, 0, p, pos);
  return rc == SYM_OK ? int(budget) : rc;
}

int sym_transcribe_beam(sym_context* c, const char* hotwords, size_t len,
                        uint32_t width, uint32_t limit, float margin,
                        uint32_t* ids, uint32_t* lengths, float* logps, int* stops) {
  if (!c || (!hotwords && len) || !ids || !lengths || !logps || !stops || !width || !limit ||
      margin < 0 || !std::isfinite(margin)) return SYM_INVALID;
  if (width > 4 || limit > 512) return SYM_LIMIT;
  if (c->speech && c->speech->frame_decoder()) return SYM_INVALID;
  const int budget = begin_speech(c, hotwords, len, limit);
  if (budget < 0) return budget;
  if (!budget) {
    lengths[0] = 0;
    logps[0] = 0.f;
    stops[0] = SYM_EOS;
    return 1;
  }
  const int count = search_paths(c, width, budget, margin, ids, limit, lengths, logps);
  for (int i = 0; i < count; ++i)
    stops[i] = lengths[i] < uint32_t(budget) ? SYM_EOS :
               (uint32_t(budget) < limit ? SYM_DURATION_BUDGET : SYM_TOKEN_BUDGET);
  return count;
}

namespace {
using LocalChoice = ctc::Choice;

std::string adjacent_words(const std::vector<std::vector<LocalChoice>>& chunks, size_t index, bool left) {
  // Calibration uses Unicode character offsets, never byte offsets inside a Mandarin character.
  std::string result;
  unsigned needed = 18;
  while (needed && (left ? index > 0 : index+1 < chunks.size())) {
    const auto& part = chunks[left ? --index : ++index].front().text;
    size_t pos = left ? part.size() : 0;
    auto trailing = [&](size_t i) { return (uint8_t(part[i])&0xc0) == 0x80; };
    while (needed && (left ? pos != 0 : pos < part.size())) {
      if (left) { --pos; while (pos && trailing(pos)) --pos; }
      else { ++pos; while (pos < part.size() && trailing(pos)) ++pos; }
      --needed;
    }
    if (left) result.insert(0, part, pos);
    else result.append(part, 0, pos);
  }
  return result;
}

int score_choices(sym_context* c, std::vector<std::vector<LocalChoice>>& chunks, size_t index,
                  uint32_t prefix, float weight, float bonus) {
  auto& row = chunks[index];
  if (!weight || row.size() == 1) return 0;
  auto left = adjacent_words(chunks, index, true);
  auto right = adjacent_words(chunks, index, false);
  ctc::Tokens ids, offsets{0};
  for (const auto& item : row) {
    auto s = left + item.text + right;
    auto first = s.find_first_not_of(" \t\r\n");
    if (first != std::string::npos) {
      const size_t length = s.find_last_not_of(" \t\r\n")-first+1;
      const size_t start = ids.size();
      ids.resize(start+length);
      int count = sym_encode(c->m, s.data()+first, length, ids.data()+start, length);
      if (count < 0) return count;
      ids.resize(start+count);
    }
    if (prefix == 2) ids.push_back(2);
    offsets.push_back(uint32_t(ids.size()));
  }
  if (ids.empty()) return 0;
  std::vector<float> scores(row.size());
  int err = sym_rank(c, prefix, ids.data(), uint32_t(ids.size()), offsets.data(), uint32_t(row.size()),
                     1, scores.data());
  if (err) return err;
  for (size_t i = 0; i < scores.size(); ++i) {
    row[i].score += weight*(scores[i]+bonus*float(offsets[i+1]-offsets[i]));
  }
  return int(std::max_element(row.begin(), row.end(), [](const auto& a, const auto& b) {
    return a.score < b.score;
  })-row.begin());
}
}  // namespace

int sym_transcribe_ranked(sym_context* c, uint32_t width, float weight, float bonus, int conditioned,
                          uint32_t* ids, uint32_t limit, int* stop) {
  return sym_transcribe_pruned(c, width, weight, bonus, conditioned, 0.f, ids, limit, stop);
}

namespace {
bool english_draft(const sym_model* model, std::span<const uint32_t> draft, uint32_t required) {
  // Protect short code switches even when the acoustic classifier is confident.
  bool in_word = false;
  uint32_t words = 0;
  for (auto id : draft) {
    for (unsigned char ch : model->piece(id)) {
      if (ch >= 128) return false;
      const bool letter = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
      if (letter && !in_word) ++words;
      in_word = letter || (in_word && ch == 39);
    }
  }
  return words >= required;
}

int bilingual_english(sym_context* c, const float* pcm, uint32_t samples, SpeechResult& result);

int english_tokens(sym_context* c, const float* pcm, uint32_t samples, uint32_t* ids,
                   uint32_t limit, int* stop, int* used) {
  auto* decoder = c->audio->frame_decoder();
  auto read = [&](const float* window, uint32_t count) -> SpeechViews {
    // Longer recordings use different boundaries for CTC overlap and decoder pauses.
    if (samples != count && sym_prepare_audio(c, window, count)) return {};
    uint32_t frames = 0;
    const float* output = c->audio->projected(frames);
    const auto& taps = decoder->intermediate;
    return {taps[0], taps[1], taps[2], std::span(output, frames*512)};
  };
  // A standalone English encoder reads PCM. Its cross-attention cache
  // needn't overlap the multilingual states. Long recordings already have
  // a merged lattice, while a single window needs its states if it falls back.
  SpeechResult result;
  if (decoder->english->bilingual) {
    if (int rc = bilingual_english(c, pcm, samples, result)) return rc;
    if (result.empty()) return 0;
  } else {
    const bool standalone = !decoder->english->shared;
    if (standalone) c->audio->clear();
    result = decoder->english->recognize(pcm, samples, read);
    if (result.empty()) {
      if (standalone && samples <= 35u*16000) return sym_prepare_audio(c, pcm, samples);
      return 0;
    }
  }
  auto& tokens = result.ids;
  if (tokens.empty()) {
    const auto& text = result.text;
    tokens.resize(text.size());
    const int n = sym_encode(c->m, text.data(), text.size(), tokens.data(), tokens.size());
    if (n < 0) return n;
    tokens.resize(n);
  }
  const size_t count = tokens.size();
  *used = 1;
  *stop = count > limit ? SYM_TOKEN_BUDGET : SYM_EOS;
  const auto size = std::min<size_t>(limit, count);
  std::copy_n(tokens.begin(), size, ids);
  return int(size);
}

int recording_frames(sym_context* c, const float* pcm, uint32_t samples,
                     std::vector<ctc::Frame>& out, bool& english, bool* mandarin) {
  if (samples < 400) return SYM_LIMIT;
  if (!c->audio) return SYM_NO_AUDIO;
  auto* decoder = c->audio->frame_decoder();
  if (!decoder) return SYM_INVALID;
  // Match the frontend's analysis window and six-frame stride. Balance the
  // windows so the last word always has context, even just above 35 seconds.
  constexpr uint32_t stride = 960, overlap = 80, advance = 500;
  const uint32_t total = 1 + (samples-400)/stride;
  const uint32_t windows = samples <= 35u*16000 ? 1 : (total-overlap+advance-1)/advance;
  const uint32_t span = windows == 1 ? total : total-overlap;
  std::vector<ctc::Frame> frames;
  bool voiced = false;
  for (uint32_t i = 0; i < windows; ++i) {
    const uint32_t first = uint32_t(uint64_t(span)*i/windows);
    const uint32_t end = i+1 == windows ? total : uint32_t(uint64_t(span)*(i+1)/windows)+overlap;
    const uint32_t start = first*stride;
    const uint32_t length = end == total ? samples-start : (end-first)*stride;
    int rc = sym_prepare_audio(c, pcm+start, length);
    if (rc) return rc;
    rc = decoder->lattice(frames);
    if (rc) return rc;
    if (windows == 1) { out.swap(frames); return SYM_OK; }
    if (frames.empty()) {
      // A VAD-suppressed window still occupies time in the next overlap.
      ctc::Frame silence{};
      silence.blank = 20.f;
      silence.weights.fill(-INFINITY);
      frames.assign(end-first, silence);
    } else {
      if (frames.size() != end-first) return SYM_FORMAT;
      voiced = true;
      if (mandarin && !ctc::mandarin_window(decoder->style, c->mandarin && c->mandarin->model.bilingual()))
        *mandarin = false;
      if (english) {
        // Reuse the CTC peaks already computed for overlap alignment.
        ctc::Tokens draft;
        uint32_t previous = 0;
        for (const auto& row : frames) {
          const uint32_t word = row.blank < 0.f ? row.ids[0] : 0;
          if (word && word != previous) draft.push_back(word);
          previous = word;
        }
        english = decoder->min_english_words && english_draft(c->m, draft, decoder->min_english_words);
      }
    }
    ctc::join_window(out, frames, i ? overlap : 0);
  }
  if (!voiced) out.clear();
  return SYM_OK;
}

int rank_audio(sym_context* c, const float* pcm, uint32_t samples, uint32_t width,
               float weight, float bonus, int conditioned, float max_gap,
               uint32_t* ids, uint32_t limit, int* stop, int* used_english = nullptr,
               bool* mandarin = nullptr) {
  if (!c || !width || !ids || !limit || !stop || !std::isfinite(weight) || weight < 0 ||
      !std::isfinite(bonus) || !std::isfinite(max_gap) || max_gap < 0) return SYM_INVALID;
  if (width > 32) return SYM_LIMIT;
  if (!pcm && !c->speech) return SYM_NO_AUDIO;
  try {
    c->ranked.reset();
    auto record = std::make_unique<RankedRecording>();
    auto& frames = record->frames;
    if (pcm) {
      bool english = used_english != nullptr;
      int rc = recording_frames(c, pcm, samples, frames, english, mandarin);
      if (rc) return rc;
      if (english && !frames.empty()) {
        rc = english_tokens(c, pcm, samples, ids, limit, stop, used_english);
        if (rc) return rc;
      }
    }
    auto* decoder = c->speech->frame_decoder();
    if (!decoder) return SYM_INVALID;
    int rc = pcm ? SYM_OK : decoder->lattice(frames);
    if (rc) return rc;
    if (frames.empty()) { c->ranked = std::move(record); *stop = SYM_EOS; return 0; }
    const auto blocks = decoder->hypotheses(frames, width);
    std::vector<std::vector<LocalChoice>> chunks;
    for (const auto& paths : blocks) {
      auto& row = chunks.emplace_back();
      for (const auto& path : paths) {
        std::string text;
        for (auto id : path.tokens) text.append(c->m->piece(id));
        auto same = std::find_if(row.begin(), row.end(), [&](const auto& p){ return p.text == text; });
        if (same == row.end()) row.push_back({std::move(text), path.score, &path.tokens});
        else same->score = ctc::logadd(same->score, path.score);
      }
      auto best = std::max_element(row.begin(), row.end(), [](const auto& a, const auto& b) {
        return a.score < b.score;
      });
      std::iter_swap(row.begin(), best);
#ifdef SONGYAN_SPELLING_TRAINING
      if (c->observe) {
        for (const auto& entry : row) {
          bool retained = max_gap <= 0 || entry.score >= row.front().score-max_gap;
          c->observe(retained ? 1 : 2, uint32_t(chunks.size()-1), entry.text.data(),
                     entry.text.size(), entry.score-row.front().score);
        }
      }
#endif
      // Paths with distinct token boundaries can contribute mass to the same word.
      if (max_gap > 0.f) {
        const float cutoff = row.front().score-max_gap;
        std::erase_if(row, [cutoff](const auto& option) { return option.score < cutoff; });
      }
    }
    const uint32_t prompt[] = {1, 13};
    const uint32_t prefix = conditioned ? 2 : 1;
    rc = sym_forward(c, 0, prompt, prefix);
    if (rc) return rc;
    *stop = SYM_EOS;
    uint32_t length = 0;
    std::vector<size_t> selected(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
      int result = score_choices(c, chunks, i, prefix, weight, bonus);
      if (result < 0) return result;
      selected[i] = size_t(result);
    }
    if (!decoder->spellings.offsets.empty()) selected = decoder->spellings.choose(chunks);
    for (size_t i = 0; i < chunks.size(); ++i) {
      for (auto id : *chunks[i][selected[i]].path) {
        if (length == limit) { *stop = SYM_TOKEN_BUDGET; return int(length); }
        ids[length++] = id;
      }
    }
    record->ids.assign(ids, ids+length);
#ifdef SONGYAN_SPELLING_TRAINING
    c->transcript(3, record->ids);
#endif
    c->ranked = std::move(record);
    return int(length);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

}  // namespace

int sym_transcribe_pruned(sym_context* c, uint32_t width, float weight, float bonus, int conditioned,
                          float max_gap, uint32_t* ids, uint32_t limit, int* stop) {
  return rank_audio(c, nullptr, 0, width, weight, bonus, conditioned, max_gap, ids, limit, stop);
}

int sym_transcribe_recording(sym_context* c, const float* pcm, uint32_t samples, uint32_t width,
                             float weight, float bonus, int conditioned, float max_gap,
                             uint32_t* ids, uint32_t limit, int* stop) {
  if (!c || !pcm) return SYM_INVALID;
  int result = rank_audio(c, pcm, samples, width, weight, bonus, conditioned, max_gap, ids, limit, stop);
  sym_clear_audio(c);
  return result;
}

namespace {
struct WrittenSpeech {
  uint32_t han = 0;
  uint32_t digits = 0;
  uint32_t latin = 0;
  bool dialect = false;
  bool valid = true;
};

// The emission vocabulary has byte fallback, so its last token can end
// inside a character. Never replace an intact draft with truncated UTF-8.
WrittenSpeech writing(const sym_model& keyboard, const uint32_t* ids, uint32_t n) {
  WrittenSpeech s;
  uint32_t cp = 0, minimum = 0, left = 0;
  for (uint32_t i = 0; i < n; ++i) {
    for (unsigned char byte : keyboard.piece(ids[i])) {
      if (!left) {
        if (byte < 128) { cp = byte; minimum = 0; }
        else if (byte >= 0xc2 && byte < 0xe0) { cp = byte & 31; minimum = 128; left = 1; }
        else if (byte >= 0xe0 && byte < 0xf0) { cp = byte & 15; minimum = 2048; left = 2; }
        else if (byte >= 0xf0 && byte <= 0xf4) { cp = byte & 7; minimum = 65536; left = 3; }
        else { s.valid = false; return s; }
      } else {
        if ((byte & 192) != 128) { s.valid = false; return s; }
        cp = (cp<<6) | (byte&63);
        --left;
      }
      if (left) continue;
      if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp < 0xe000) || cp == 0xfffd) {
        s.valid = false;
        return s;
      }
      if (cp >= 0x3400 && cp <= 0x9fff) ++s.han;
      if ((cp >= '0' && cp <= '9') || (cp >= 0xff10 && cp <= 0xff19)) ++s.digits;
      if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) ++s.latin;
      if (std::u32string_view(U"佢喺嘅咗冇啲係唔嗰嘢咩嚟咁").find(cp) != std::u32string_view::npos)
        s.dialect = true;
    }
  }
  s.valid = !left;
  return s;
}

// A reader window has its own caches. Only the expanded keyboard IDs survive.
int read_window(MandarinBranch& branch, const float* pcm, uint32_t samples,
                ReadingEvidence* evidence, std::vector<uint32_t>& tokens) {
  struct Clear {
    Acoustic* encoder;
    ~Clear() { encoder->clear(); }
  } clear{branch.encoder.get()};
  if (int rc = branch.encoder->prepare(pcm, samples)) return rc;
  const auto& model = branch.model;
  sym_context child(&model, 1024);
  child.reading = evidence;
  child.speech = branch.encoder.get();
  child.audio_samples = samples;
  int end;
  uint32_t units[384];
  int n = sym_transcribe(&child, nullptr, 0, units, 384, &end);
  if (n < 0) return n;
  if (end != SYM_EOS) return 0;
  for (int i = 0; i < n; ++i)
    tokens.insert(tokens.end(), model.paths+model.offsets[units[i]], model.paths+model.offsets[units[i]+1]);
  return n;
}

int bilingual_english(sym_context* c, const float* pcm, uint32_t samples, SpeechResult& result) {
  if (!c->mandarin || !c->mandarin->model.bilingual()) return 0;
  SpeechResult complete;
  while (samples) {
    const uint32_t duration = speech_window(pcm, samples);
    ReadingEvidence evidence{c->mandarin->model.h.vocab, true};
    SpeechResult part;
    int n = read_window(*c->mandarin, pcm, duration, &evidence, part.ids);
    if (n <= 0) return n;
    const auto script = writing(*c->m, part.ids.data(), uint32_t(part.ids.size()));
    if (!script.valid || script.han || !script.latin) return 0;
    complete.join(part);
    pcm += duration;
    samples -= duration;
  }
  result = std::move(complete);
  return 0;
}

bool single_han(std::string_view word) {
  if (word.size() != 3 || (uint8_t(word[0]) & 240) != 224) return false;
  auto cp = ((word[0]&15)<<12) | ((word[1]&63)<<6) | (word[2]&63);
  return cp >= 0x3400 && cp <= 0x9fff;
}

struct SpellingScore { float first=0, span=0, continuation=0, end=0; };

// Include the next few characters. They often resolve a homophone that
// cannot be decided from the left context alone.
SpellingScore spelling_score(sym_context& ctx, const ctc::Tokens& words, uint32_t start, uint32_t end) {
  SpellingScore score;
  const size_t begin = start > 16 ? start-16 : 0;
  const size_t limit = std::min<size_t>(words.size(),end+5);
  ctx.length = 0;
  ctx.append(1);
  for (size_t k = begin; k < start; ++k) ctx.append(words[k]);
  for (size_t k = start; k < limit; ++k) {
    float value = ctx.score_token(words[k],true);
    if (k == start) score.first = value;
    if (k < end) score.span += value;
    else score.continuation += value;
    ctx.append(words[k]);
  }
  if (limit == words.size()) score.end = ctx.score_token(2,true);
  return score;
}

template<class Decide>
bool choose_spelling(sym_context& ctx, const FrameDecoder& decoder, uint32_t samples,
                     const ReadingEvidence& ev, ctc::Tokens& rendered, bool score_text, Decide decide) {
  const auto& [frames,draft] = *ctx.ranked;
  if (ev.mandarin < .95f || rendered.size() > 192) return false;
  const auto words = writing(*ctx.m,rendered.data(),uint32_t(rendered.size()));
  if (!words.valid || words.dialect || words.latin || words.digits ||
      words.han < 3 || words.han > 64 || 3*std::max<size_t>(draft.size(),words.han) >
                                              4*std::min<size_t>(draft.size(),words.han)) return false;
  ctc::Tokens reading, at;
  std::vector<float> margins;
  for (uint32_t i = 0; i < rendered.size(); ++i) {
    auto word = ctx.m->piece(rendered[i]);
    if (single_han(word)) {
      reading.push_back(rendered[i]);
      margins.push_back((*ev.margins)[i]);
      at.push_back(i);
    } else if (word != "，" && word != "。" && word != "？" && word != "！" && word != "、" &&
               word != "：" && word != "；" && word != "“" && word != "”" &&
               word.find_first_not_of(" .,!?:;") != std::string_view::npos) return false;
  }
  if (reading == draft) return false;
  // A reranked Han-only draft can mask an English word or a number in
  // the original acoustic path. Reuse the frame peaks to check for it.
  ctc::Tokens greedy;
  uint32_t previous = 0;
  for (const auto& row : frames) {
    uint32_t best = row.blank < 0 ? row.ids[0] : 0;
    if (best && best != previous) greedy.push_back(best);
    previous = best;
  }
  auto raw = writing(*ctx.m,greedy.data(),uint32_t(greedy.size()));
  if (!raw.valid || raw.dialect || raw.latin || raw.digits || raw.han < 2 || raw.han > 60) return false;
  if (score_text && ctx.capacity < 1+16+64+5) return false;
  const auto spans = ctc::differences(draft,reading);
  std::vector<ctc::Span> trace;
  ctc::support(frames,draft,&trace);
  float changed = 0;
  for (const auto& part : spans) changed += part.width();
  std::vector<uint8_t> accepted;
  for (const auto& part : spans) {
    const auto [a,b,x,y] = part;
    float low = 20, sum = 0;
    for (auto k = x; k < y; ++k) {
      float value = std::min(20.f,margins[k]);
      low = std::min(low,value);
      sum += value;
    }
    const auto& style = decoder.style;
    ctc::SpellingChoice::Features f{
      float(b-a), float(y-x), float(y-x)-float(b-a), float(a == 0), float(b == draft.size()),
      a/float(draft.size()), float(draft.size()-b), float(draft.size()), float(reading.size()),
      float(spans.size()), changed, samples/16000.f, 16000.f*draft.size()/samples,
      float(decoder.short_reply), style[0], style[1], style[2], style[3],
      std::min(14.f,-std::log(std::max(1.e-7f,1-ev.mandarin))), ev.margin/ev.count,
      float(ev.ambiguous)/ev.count, x == y ? 0.f : low, sum/std::max(1u,y-x),
      x ? margins[x-1] : -1.f, y < margins.size() ? margins[y] : -1.f
    };
    auto acoustic = ctc::frame_evidence(frames,trace,draft,reading,part);
    std::copy(acoustic.begin(),acoustic.end(),f.begin()+25);
    if (score_text) {
      ctc::Tokens alternate(draft.begin(),draft.begin()+a);
      alternate.insert(alternate.end(),reading.begin()+x,reading.begin()+y);
      alternate.insert(alternate.end(),draft.begin()+b,draft.end());
      auto left = spelling_score(ctx,draft,a,b);
      auto right = spelling_score(ctx,alternate,a,a+(y-x));
      auto p = f.begin()+ctc::SpellingChoice::ACOUSTIC;
      auto compare = [&](float u, float v) { *p++ = u; *p++ = v; *p++ = v-u; };
      compare(left.first,right.first);
      compare(left.span,right.span);
      compare(left.continuation,right.continuation);
      compare(left.end,right.end);
      compare(left.span+left.continuation,right.span+right.continuation);
      compare(left.span/std::max(1u,b-a),right.span/std::max(1u,y-x));
    }
    accepted.push_back(decide(draft,reading,part,f));
#ifdef SONGYAN_SPELLING_TRAINING
    if (ctx.observe) {
      // Offsets refer to individual Han characters in these two strings.
      if (accepted.size() == 1) {
        ctx.transcript(5, draft);
        ctx.transcript(6, reading);
      }
      uint32_t bounds[] = {a,b,x,y};
      ctx.observe(7, uint32_t(accepted.size()-1), reinterpret_cast<const char*>(bounds),
                  sizeof(bounds), float(accepted.back()));
    }
#endif
  }
  rendered = ctc::combine(draft,rendered,at,spans,accepted);
  return true;
}

int read_mandarin(sym_context* c, const float* pcm, uint32_t samples, const uint32_t* draft_ids,
                  int count, uint32_t* ids, uint32_t limit, int* stop) {
  if (!c->mandarin || count <= 0 || *stop != SYM_EOS) return 0;
  const auto draft = writing(*c->m, draft_ids, count);
  if (!draft.valid || draft.dialect) return 0;
  const auto& decoder = *c->audio->frame_decoder();
  const auto& style = decoder.style;
  const bool routed = style != std::array<float,4>{};
  const bool long_form = samples >= 15u*16000 && draft.han >= 12;
  const bool multiple = samples > 35u*16000;
  const bool multi_review = multiple && c->mandarin->model.bilingual();
  // A switch can have a very confident monolingual transcript. Keep the
  // bilingual decoder's words unless the acoustic evidence supports reading.
  const bool dominant = ctc::mandarin_with_acronyms(style, draft.han, draft.latin, long_form, multi_review);
  const bool reading = dominant ||
                       (style[0] > .7f && draft.han >= 12 && 25*draft.latin <= 4*draft.han);
  const bool short_draft = draft.han < 5;
  const bool compare = routed && decoder.spelling_choice && samples < 8u*16000 && c->ranked &&
      !decoder.min_english_words && count >= 4 && count <= 64 && draft.han == uint32_t(count) &&
      std::all_of(draft_ids,draft_ids+count,[&](uint32_t id) { return single_han(c->m->piece(id)); });
  if (!routed) {
    if (draft.latin || draft.han < 12) return 0;
  } else if (!draft.han || style[2] >= .5f || (draft.latin && !reading) ||
             (short_draft && !compare && (samples >= 15u*16000 || style[3] >= .5f))) {
    return 0;
  }
  if (multiple && (!long_form || (draft.latin && !dominant))) return 0;
  auto& branch = *c->mandarin;
  auto& model = branch.model;
  std::vector<uint32_t> result;
  result.reserve(count);
  // A short tail should not veto a whole Mandarin paragraph. For mixed
  // speech, require a clear reading in every window before merging words.
  const bool pool = multi_review && routed && !draft.latin;
  ctc::ReadingConfidence paragraph;
  uint32_t remaining = samples;
  bool review_initials = dominant && model.bilingual();
  while (remaining) {
    const auto duration = speech_window(pcm, remaining);
    const bool primary = model.primary_rows && (!draft.latin || model.bilingual());
    ReadingEvidence evidence{primary ? model.primary_rows : model.h.vocab};
    // Use the same decision across windows, including the short final one.
    evidence.long_mandarin = long_form && !draft.latin && style[0]+style[1] > .9f;
    std::vector<float> margins;
    if (compare) evidence.margins = &margins;
    int n = read_window(branch, pcm, duration, routed || model.primary_rows ? &evidence : nullptr, result);
    if (n <= 0) return n;
#ifdef SONGYAN_SPELLING_TRAINING
    c->transcript(4, result);
#endif
    if (compare) {
      const auto& choice = *decoder.spelling_choice;
      auto decide = [&](const auto&, const auto&, auto, const auto& f) {
        return choice.prefer_reading(f,decoder.spelling_trees);
      };
      if (choose_spelling(*c,decoder,samples,evidence,result,
                          decoder.spelling_trees || choice.needs_keyboard(),decide)) break;
    }
    if (multiple && evidence.mandarin < .95f) return 0;
    review_initials &= evidence.mandarin >= .95f;
    if (routed) {
      // Read speech already has independent acoustic support and passed the
      // reader's language check. Short conversational turns need both signals.
      const bool clear = !multiple && !draft.latin && style[3] < .5f &&
                         (style[0] > .7f ||
                          (evidence.mandarin >= .95f && (short_draft || samples < 8u*16000)));
      if (!clear) {
        if (short_draft) return 0;
        const float gap = evidence.margin/evidence.count;
        const float weak = float(evidence.ambiguous)/evidence.count;
        if (pool) {
          paragraph.add(gap, weak, n);
        } else if (long_form) {
          if (gap < 6.f || weak >= .2f) return 0;
        } else if (!(reading && gap >= 7.f) && (draft.latin || gap < 8.f || weak >= .15f)) {
          return 0;
        }
      }
    }
    pcm += duration;
    remaining -= duration;
  }
  if (pool && !paragraph.clear()) return 0;
  auto revised = writing(*c->m, result.data(), uint32_t(result.size()));
  const bool numbers = !multiple && draft.digits >= 2 && c->audio->frame_decoder()->written;
  if ((draft.latin || numbers) && revised.valid) {
    auto raw = [&](const uint32_t* tokens, size_t size) {
      std::string text;
      for (size_t i = 0; i < size; ++i) text += c->m->piece(tokens[i]);
      return text;
    };
    auto mixed = ctc::keep_words(raw(draft_ids,count),raw(result.data(),result.size()),numbers,review_initials);
    if (mixed.empty() && draft.latin) return 0;
    if (mixed.empty()) mixed = raw(result.data(),result.size());
    result.resize(mixed.size());
    int len = sym_encode(c->m,mixed.data(),mixed.size(),result.data(),result.size());
    if (len < 0) return len;
    result.resize(len);
    revised = writing(*c->m, result.data(), len);
  }
  uint32_t a = draft.han + draft.digits, b = revised.han + revised.digits;
  if (!revised.valid || 3*a > 4*b || 3*b > 4*a) return 0;
  if (result.size() > limit) *stop = SYM_TOKEN_BUDGET;
  auto keep = std::min(limit, uint32_t(result.size()));
  std::copy_n(result.begin(), keep, ids);
  return int(keep);
}
}  // namespace

#ifdef SONGYAN_SPELLING_TRAINING
extern "C" SYM_API void sym_training_observe(sym_context* c, sym_context::Observer fn) {
  c->observe = fn;
}

// This API exists only in the offline training build. The caller provides
// two 64-token rows and at most 64 rows of four offsets plus 53 features.
extern "C" SYM_API int sym_training_spellings(sym_context* c, const float* pcm, uint32_t samples,
                                              uint32_t* words, uint32_t* lengths, float* rows) {
  if (!c || !c->mandarin || !words || !lengths || !rows || !pcm) return SYM_INVALID;
  lengths[0] = lengths[1] = 0;
  if (samples >= 8u*16000) return 0;
  struct Clear {
    sym_context* ctx;
    ~Clear() { sym_clear_audio(ctx); }
  } clear{c};
  try {
    if (int rc = sym_prepare_audio(c,pcm,samples)) return rc;
    auto* decoder = c->audio->frame_decoder();
    if (!decoder || decoder->min_english_words || decoder->style[2] >= .5f) return 0;
    if (int rc = decoder->review(pcm,samples,SYM_REVIEW_EXTENDED)) return rc;
    uint32_t tokens[64];
    int stop;
    int n = rank_audio(c,nullptr,0,12,.1f,8.f,0,2.f,tokens,64,&stop);
    if (n < 0) return n;
    if (stop != SYM_EOS || n < 4) return 0;
    auto script = writing(*c->m,tokens,n);
    if (!script.valid || script.dialect) return 0;
    for (int i = 0; i < n; ++i)
      if (!single_han(c->m->piece(tokens[i]))) return 0;
    const auto& model = c->mandarin->model;
    ReadingEvidence ev{model.primary_rows ? model.primary_rows : model.h.vocab};
    std::vector<float> margins;
    ev.margins = &margins;
    ctc::Tokens rendered;
    int rc = read_window(*c->mandarin,pcm,samples,&ev,rendered);
    if (rc <= 0) return rc;
    int count = 0;
    auto collect = [&](const ctc::Tokens& draft, const ctc::Tokens& reading, ctc::Difference gap,
                       const ctc::SpellingChoice::Features& f) {
      if (!count) {
        std::copy(draft.begin(),draft.end(),words);
        std::copy(reading.begin(),reading.end(),words+64);
        lengths[0] = draft.size();
        lengths[1] = reading.size();
      }
      float* row = rows + count++ * (4+f.size());
      row[0] = gap.a;
      row[1] = gap.b;
      row[2] = gap.x;
      row[3] = gap.y;
      std::copy(f.begin(),f.end(),row+4);
      return false;
    };
    choose_spelling(*c,*decoder,samples,ev,rendered,true,collect);
    return count;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
#endif

int sym_transcribe_routed(sym_context* c, const float* pcm, uint32_t samples,
                          uint32_t width, float weight, float bonus, float max_gap,
                          uint32_t* ids, uint32_t limit, int* stop, int* used_english) {
  if (!c || !pcm || !ids || !limit || !stop || !used_english || !width || !std::isfinite(weight) ||
      weight < 0.f || !std::isfinite(bonus) || !std::isfinite(max_gap) || max_gap < 0.f) return SYM_INVALID;
  *used_english = 0;
  if (width > 32) return SYM_LIMIT;
  auto* decoder = c->audio ? c->audio->frame_decoder() : nullptr;
  if (!decoder) return SYM_NO_AUDIO;
  struct Clear {
    sym_context* ctx;
    ~Clear() { sym_clear_audio(ctx); }
  } clear{c};
  auto reviewed = [&](int size) {
    if (size<=0 || !c->phrase_index || *stop!=SYM_EOS || *used_english || samples<15u*16000)
      return size;
    try {
      int bytes = sym_decode(c->m,ids,size,nullptr,0);
      if (bytes<=0) return bytes;
      std::string text(size_t(bytes), '\0');
      sym_decode(c->m,ids,size,text.data(),text.size());
      std::vector<ctc::Span> trace;
      std::vector<size_t> offsets;
      auto evidence = [&](size_t begin, uint16_t candidate) -> PronunciationCost {
        // A forced trace grows quadratically. Keep its size bounded by one
        // acoustic window. The spelling-only pass also works on longer audio.
        if (!c->ranked || samples>35u*16000) return {};
        const auto& [frames,tokens] = *c->ranked;
        if (offsets.empty()) {
          offsets.push_back(0);
          for (uint32_t id : tokens) offsets.push_back(offsets.back()+c->m->piece(id).size());
          ctc::support(frames,tokens,&trace);
        }
        if (trace.empty()) return {};
        auto found = std::lower_bound(offsets.begin(),offsets.end(),begin);
        if (found==offsets.end() || *found!=begin) return {};
        size_t ix = size_t(found-offsets.begin());
        if (ix>=tokens.size() || offsets[ix+1]-begin!=3) return {};
        const ctc::Frame* peak = nullptr;
        for (size_t j=trace[ix].first;j<trace[ix].end;++j) {
          const auto& row = frames[j];
          if (row.ids[0]==tokens[ix] && row.blank<0.f && (!peak || row.blank<peak->blank)) peak=&row;
        }
        if (!peak) return {};
        PronunciationCost score;
        score.present = true;
        for (size_t j=1;j<peak->ids.size();++j) {
          auto word = c->m->piece(peak->ids[j]);
          if (word.size()!=3 || (uint8_t(word[0])&0xf0)!=0xe0) continue;
          auto cp = uint16_t(((word[0]&15)<<12) | ((word[1]&63)<<6) | (word[2]&63));
          if (cp<0x4e00 || cp>0x9fff) continue;
          double gap=std::round(-peak->weights[j]*1000.)*.001;
          score.runner_up=std::min(score.runner_up,gap);
          if (cp==candidate) score.proposed=std::min(score.proposed,gap);
        }
        return score;
      };
      if (!c->phrase_index->correct(text,samples,evidence)) return size;
      std::vector<uint32_t> updated(text.size());
      int count = sym_encode(c->m,text.data(),text.size(),updated.data(),updated.size());
      if (count<0) return count;
      if (uint32_t(count)>limit) *stop = SYM_TOKEN_BUDGET;
      size_t keep = std::min(limit,uint32_t(count));
      std::copy_n(updated.begin(),keep,ids);
      return int(keep);
    } catch (const std::bad_alloc&) { return int(SYM_MEMORY); }
  };
  if (samples > 35u*16000) {
    bool mandarin = bool(c->mandarin);
    int size = reviewed(rank_audio(c, pcm, samples, width, weight, bonus, 0, max_gap,
                                   ids, limit, stop, decoder->english ? used_english : nullptr, &mandarin));
    if (size <= 0 || !mandarin || *used_english) return size;
    try {
      int n = read_mandarin(c, pcm, samples, ids, size, ids, limit, stop);
      return n ? n : size;
    } catch (const std::bad_alloc&) { return SYM_MEMORY; }
  }
  int status = sym_prepare_audio(c, pcm, samples);
  if (status) return status;
  try {
    const bool direct = c->mandarin && samples >= 8u*16000 &&
                        decoder->style[0] + decoder->style[1] > .9f;
    bool tried_mandarin = false;
    if (decoder->min_english_words || direct || decoder->short_reply) {
      uint32_t draft[600];
      int end;
      const int count = sym_transcribe(c, nullptr, 0, draft, 600, &end);
      if (count < 0) return count;
      if (end == SYM_EOS && decoder->min_english_words &&
          english_draft(c->m, {draft, size_t(count)}, decoder->min_english_words)) {
        int n = english_tokens(c, pcm, samples, ids, limit, stop, used_english);
        if (n) return n;
      }
      if ((direct || decoder->short_reply) && end == SYM_EOS && count > 0) {
        const auto script = writing(*c->m, draft, count);
        // On a short affirmative or filler the second acoustic view and LM
        // can replace the whole utterance. Preserve a complete Han reply.
        if (decoder->short_reply && script.valid && !script.latin && !script.digits &&
            !script.dialect && script.han && script.han <= 2) {
          const auto keep = std::min(limit, uint32_t(count));
          *stop = keep < uint32_t(count) ? SYM_TOKEN_BUDGET : SYM_EOS;
          std::copy_n(draft, keep, ids);
          return int(keep);
        }
        // For clear Mandarin, avoid ranking a draft the reader will replace.
        if (direct && script.valid && !script.latin && !script.dialect && script.han >= 12) {
          tried_mandarin = true;
          int n = read_mandarin(c, pcm, samples, draft, count, ids, limit, &end);
          if (n) { *stop = end; return n; }
        }
      }
    }
    status = decoder->review(pcm, samples, SYM_REVIEW_EXTENDED);
    if (status) return status;
    int size = reviewed(rank_audio(c, nullptr, 0, width, weight, bonus, 0, max_gap, ids, limit, stop));
    if (tried_mandarin || size <= 0) return size;
    int n = read_mandarin(c, pcm, samples, ids, size, ids, limit, stop);
    return n ? n : size;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_apply_spoken_phrases(const sym_context* c, const sym_pronunciations* table,
                             const sym_phrase* phrases, size_t count, double max_error,
                             float max_penalty, char* output, size_t capacity) {
  if (!c || !std::isfinite(max_penalty) || max_penalty < 0.f) return SYM_INVALID;
  if (!c->speech || !c->ranked) return SYM_NO_AUDIO;
  try {
    const auto& [frames, ids] = *c->ranked;
    std::string text;
    std::vector<size_t> offsets{0};
    for (auto id : ids) {
      text.append(c->m->piece(id));
      offsets.push_back(text.size());
    }
    std::vector<ctc::Span> trace;
    bool aligned = false;
    auto verify = [&](size_t begin, size_t end, std::string_view term) {
      if (!aligned) {
        ctc::support(frames, ids, &trace);
        aligned = true;
      }
      auto a = std::lower_bound(offsets.begin(), offsets.end(), begin);
      auto b = std::lower_bound(offsets.begin(), offsets.end(), end);
      if (a == offsets.end() || b == offsets.end() || *a != begin || *b != end) return false;
      ctc::Tokens proposed;
      while (!term.empty()) {
        if (term.size() < 3) return false;
        int id = c->m->find(term.substr(0, 3));
        if (id < 0) return false;
        proposed.push_back(uint32_t(id));
        term.remove_prefix(3);
      }
      return ctc::plausible(frames, trace, a-offsets.begin(), b-offsets.begin(), proposed, max_penalty);
    };
    return apply_terms(table, text, phrases, count, max_error, output, capacity, verify);
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

int sym_transcribe(sym_context* c, const char* hotwords, size_t len, uint32_t* ids,
                   uint32_t limit, int* stop) {
  if (!c || (!hotwords && len) || !ids || !limit || !stop) return SYM_INVALID;
  if (c->speech && c->speech->frame_decoder()) {
    if (len) return SYM_INVALID;
    c->length = 0;
    auto step = [](void* state, const float* projected) -> const float* {
      auto* ctx = static_cast<sym_context*>(state);
      auto d = ctx->m->h.d;
      std::copy_n(projected, d, ctx->x.data());
      ctx->advance(0);
      return ctx->states.get() + (ctx->length-1)*d;
    };
    try {
      return c->speech->frame_decoder()->decode(c->m->embed, c, step, c->capacity, ids, limit, stop);
    } catch (const std::bad_alloc&) { return SYM_MEMORY; }
  }
  const int result = begin_speech(c, hotwords, len, limit);
  if (result < 0) return result;
  if (result == 0) {
    *stop = SYM_EOS;
    return 0;
  }
  const uint32_t budget = uint32_t(result);
  for (uint32_t n = 0; n < budget; ++n) {
    if (c->reading) {
      // Reuse the prefix of the tied INT8 bank without projecting dormant
      // foreign wordpieces. The logit bias is the same for every row.
      auto head = c->m->embed;
      head.rows = c->reading->rows;
      c->scratch.multiply(head, c->states.get()+(c->length-1)*c->m->h.d, c->logits.data());
    } else {
      sym_logits(c, c->logits.data(), c->m->h.vocab);
    }
    if (!c->m->h.aligned()) suppress_repeated_cycles(ids, n, c->logits.data());
    uint32_t best = 2;
    if (c->reading) {
      float second = -INFINITY;
      for (uint32_t i = 32; i < c->reading->rows; ++i) {
        if (c->logits[i] > c->logits[best]) {
          second = c->logits[best];
          best = i;
        } else {
          second = std::max(second,c->logits[i]);
        }
      }
      const float delta = (c->logits[best]-second)*c->m->margin_scale;
      if (best >= 32 && c->reading->margins) {
        auto width = c->m->offsets[best+1]-c->m->offsets[best];
        c->reading->margins->insert(c->reading->margins->end(),width,delta);
      }
      ++c->reading->count;
      c->reading->margin += delta;
      c->reading->ambiguous += delta < 2.f;
    } else {
      for (uint32_t i = 0; i < c->m->h.vocab; ++i)
        if ((c->m->paths ? i >= 32 : (c->m->output[i] & 1)) && c->logits[i] > c->logits[best]) best = i;
    }
    if (best == 2) {
      *stop = SYM_EOS;
      return int(n);
    }
    ids[n] = best;
    if (n+1 < budget) c->append(best);
  }
  *stop = budget < limit ? SYM_DURATION_BUDGET : SYM_TOKEN_BUDGET;
  return int(budget);
}
#endif  // SONGYAN_KEYBOARD_ONLY
