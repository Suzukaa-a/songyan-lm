// Standalone inference for the speech-only Qwen3-ASR-0.6B adaptation.
// Original checkpoint by the Qwen team, Apache-2.0.
#include "songyan_dictation.h"
#include "speech_internal.h"
#include "speech_utf8.h"
#include "speech_routing.h"

namespace songyan::mobile::dictation {
constexpr uint32_t D = 1024, H = 128, K = 8, Q = 2*K, U = 3072;
constexpr uint32_t DEPTH = 28, TILE = 32, LIMIT = 384;
constexpr uint32_t END = 2, MANDARIN = 9, ENGLISH = 10;
constexpr float EPS = 1.e-6f;

struct Update {
  uint32_t rank = 0;
  const float *a, *b;
  void read(Reader& r, uint32_t rows, uint32_t width) {
    rank = width;
    a = r.take<float>(rank*D);
    b = r.take<float>(rank*rows);
  }
  void apply(const float* src, float* target, uint32_t rows) const {
    float narrow[32];
    for (uint32_t i = 0; i < rank; ++i) narrow[i] = dot(a+i*D,src,D);
    for (uint32_t i = 0; i < rows; ++i) target[i] += dot(b+i*rank,narrow,rank);
  }
};

struct Layer {
  const float *pre, *qn, *kn, *post;
  QMatrix q,k,v,out,gate,up,down;
  Update dq,dv;
  void read(Reader& r) {
    pre = r.take<float>(D);
    qn = r.take<float>(H);
    kn = r.take<float>(H);
    q = r.matrix(Q*H,D);
    k = r.matrix(K*H,D);
    v = r.matrix(K*H,D);
    out = r.matrix(D,Q*H);
    post = r.take<float>(D);
    gate = r.matrix(U,D);
    up = r.matrix(U,D);
    down = r.matrix(D,U);
  }
};

struct Model {
  Mapped file;
  Header h;
  uint32_t primary = 0;
  const uint32_t* offsets;
  const char* pieces;
  QMatrix embedding;
  const float* end;
  std::array<Layer,DEPTH> blocks;
  bool duration_update = false;

  int open(const char* path) {
    int status = file.open_file(path);
    if (status) return status;
    std::memcpy(&h,file.data,sizeof(h));
    if (std::memcmp(h.magic,"SYDR",4) || h.version != 2 || h.bytes != file.size ||
        h.vocab < 32768 || h.vocab > 131072 || h.d != D || h.layers != DEPTH ||
        h.heads != Q || h.kv_heads != K || h.shared != U || h.routed || h.response ||
        h.theta != 1.e6f || h.eps != EPS || h.stride || h.enc_dim != 896 ||
        h.enc_layers != 18) return SYM_FORMAT;
    Reader r{file,h.bits};
    if (!r.read_projection_bits(7*DEPTH)) return SYM_FORMAT;
    const auto* top = r.take<uint32_t>(1);
    offsets = r.take<uint32_t>(h.vocab+1);
    if (!r.ok || *top != 32768 || offsets[0] || offsets[32] ||
        !std::is_sorted(offsets,offsets+h.vocab+1) || offsets[h.vocab] > h.vocab*128)
      return SYM_FORMAT;
    primary = *top;
    pieces = r.take<char>(offsets[h.vocab]);
    embedding = r.matrix(h.vocab,D,true);
    end = r.take<float>(D);
    for (auto& l : blocks) l.read(r);
    if (h.step) {
      const auto* delta = r.take<uint32_t>(2);
      if (!r.ok || !delta[1] || delta[1] > 32) return SYM_FORMAT;
      duration_update = !std::memcmp(delta,"SYRL",4);
      if (!duration_update && std::memcmp(delta,"SYRA",4)) return SYM_FORMAT;
      for (auto& l : blocks) {
        l.dq.read(r,Q*H,delta[1]);
        l.dv.read(r,K*H,delta[1]);
      }
    }
    return r.ok && r.offset == file.size ? SYM_OK : SYM_FORMAT;
  }
};

struct Decode {
  const Model& model;
  const bool adjusted;
  const uint32_t capacity;
  KVPages<H> cache;
  uint32_t length = 0;
  static constexpr uint32_t prompt[] = {29,21,24,2,24,29,22,24,6};
  QuantScratch arithmetic;
  Floats x, normed, residual, queries, keys, values, gate, up, logits;
  float period[H/2], cosine[TILE][H/2], sine[TILE][H/2];

  Decode(const Model& m, uint32_t frames, bool adapt)
      : model(m), adjusted(m.h.step && (adapt || !m.duration_update)),
        capacity(frames+18+LIMIT), cache(size_t(DEPTH)*K*capacity),
        x(TILE*D), normed(TILE*Q*H), residual(TILE*D), queries(TILE*Q*H), keys(TILE*D),
        values(TILE*D), gate(TILE*U), up(TILE*U), logits(m.h.vocab) {
    for (uint32_t j=0; j<H/2; ++j) period[j] = std::pow(m.h.theta,2.f*j/H);
  }

  void attend(uint32_t layer, uint32_t t, uint32_t first, uint32_t last, float* scores) {
    auto& l = model.blocks[layer];
    const uint32_t pos = length+t;
    const float* c = cosine[t];
    const float* s = sine[t];
    auto rotate = [&](float* p, const float* weights) {
      norm(p,weights,p,H,EPS);
      for (uint32_t j=0; j<H/2; ++j) {
        const float a = p[j], b = p[j+H/2];
        p[j] = a*c[j]-b*s[j];
        p[j+H/2] = b*c[j]+a*s[j];
      }
    };
    for (uint32_t k=first; k<last; ++k) {
      auto* sequence = cache.data()+(layer*K+k)*capacity;
      auto* key = keys.data()+(t*K+k)*H;
      rotate(key,l.kn);
      sequence[pos].key.store(key);
      sequence[pos].value.store(values.data()+(t*K+k)*H);
      for (uint32_t h = 2*k; h<2*k+2; ++h) {
        const auto start = (t*Q+h)*H;
        auto* q = queries.data()+start;
        rotate(q,l.qn);
        const QuantQuery<H> query(q);
        for (uint32_t j=0; j<=pos; ++j) scores[j] = sequence[j].key.dot(query)*.08838834764831845f;
        softmax(scores,pos+1);
        auto* dst = normed.data()+start;
        auto entry = [&](uint32_t j) -> const auto& { return sequence[j]; };
        sum_cached_values<H>(entry,pos+1,scores,dst);
      }
    }
  }

  void attend_batch(uint32_t layer, uint32_t n) {
    // Each group owns two query heads and its key/value history. Keep the
    // time steps in order and reuse the idle FFN workspace for softmax.
    // Allow 13 frames per second for 35 s plus 18 prompt tokens.
    static_assert(K*(35*13+18+LIMIT) <= TILE*U);
    auto heads = [&](uint32_t first, uint32_t last) {
      float* scratch = gate.data() + first*capacity;
      for (uint32_t t=0; t<n; ++t) attend(layer,t,first,last,scratch);
    };
    if (n*(length+n) < 128) heads(0,K);
    else parallel_chunks(K,2,heads);
  }

  void advance(uint32_t n, uint32_t first=0, uint32_t end=DEPTH) {
    // Rotary frequencies and positions are identical across all 28 layers.
    if (first == 0) {
      for (uint32_t t=0; t<n; ++t) {
        for (uint32_t j=0; j<H/2; ++j) {
          const float phase = (length+t)/period[j];
          cosine[t][j] = std::cos(phase);
          sine[t][j] = std::sin(phase);
        }
      }
    }
    auto project = [&](const QMatrix& w, const Floats& src, Floats& dst) {
      arithmetic.prefill(w,src.data(),dst.data(),n);
    };
    for (uint32_t i=first; i<end; ++i) {
      const auto& l = model.blocks[i];
      for (uint32_t t=0; t<n; ++t)
        norm(x.data()+t*D,l.pre,normed.data()+t*D,D,EPS);
      project(l.q,normed,queries);
      project(l.k,normed,keys);
      project(l.v,normed,values);
      if (adjusted) for (uint32_t t=0; t<n; ++t) {
        l.dq.apply(normed.data()+t*D,queries.data()+t*Q*H,Q*H);
        l.dv.apply(normed.data()+t*D,values.data()+t*D,D);
      }
      attend_batch(i,n);
      project(l.out,normed,residual);
      add(x.data(),residual.data(),1.f,n*D);
      for (uint32_t t=0; t<n; ++t)
        norm(x.data()+t*D,l.post,normed.data()+t*D,D,EPS);
      project(l.gate,normed,gate);
      project(l.up,normed,up);
      swiglu(gate.data(),up.data(),n*U);
      project(l.down,gate,residual);
      add(x.data(),residual.data(),1.f,n*D);
    }
    if (end == DEPTH) length += n;
  }

  template<size_t N>
  void embed(const uint32_t (&tokens)[N]) {
    static_assert(N <= TILE);
    for (uint32_t t=0; t<N; ++t) {
      const auto token = tokens[t];
      auto* emb = reinterpret_cast<const int8_t*>(model.embedding.data)+token*D;
      for (uint32_t i=0; i<D; ++i) x[t*D+i] = emb[i]*model.embedding.scales[token];
    }
  }

  template<size_t N>
  void append(const uint32_t (&tokens)[N]) {
    embed(tokens);
    advance(N);
    // Only the last row predicts the next token after a causal prefill.
    if constexpr (N>1) std::copy_n(x.data()+(N-1)*D,D,x.data());
  }

  // A partial tile is never published. Release may overwrite its scratch
  // and KV slots immediately, including when the recording was cut earlier.
  uint32_t next_layer = 0;

  void warm(const float* input, uint32_t n) {
    if (length) {
      const auto left = length - std::size(prompt);
      if (left+TILE > n) return;
      if (!next_layer) std::copy_n(input+left*D,TILE*D,x.data());
    } else if (!next_layer) {
      embed(prompt);
    }
    // The prompt first faults in the decoder weights on a cold recording.
    const auto end = std::min(DEPTH,next_layer+(length ? 7u : 2u));
    advance(length ? TILE : std::size(prompt),next_layer,end);
    next_layer = end == DEPTH ? 0 : end;
  }

  void audio(const float* input, uint32_t count) {
    std::copy_n(input,count*D,x.data());
    advance(count);
  }

  void head(uint32_t rows) {
    norm(x.data(),model.end,normed.data(),D,EPS);
    auto table = model.embedding;
    table.rows = rows;
    arithmetic.multiply(table,normed.data(),logits.data());
  }

  std::string read(const float* input, uint32_t n, int& stop, int& language,
                   SpeechInterrupt interrupt, SpeechReview* review, const CheckText& check_text) {
    // These control IDs are part of the speech decoder's own prompt.
    if (!length) append(prompt);
    for (uint32_t left=length-std::size(prompt); left<n; left+=TILE) {
      interrupt();
      audio(input+left*D,std::min(TILE,n-left));
    }
    append({7,2,24,29,23,24,25});
    head(32);
    uint32_t lang = MANDARIN;
    for (uint32_t i : {10,11,28}) if (logits[i] > logits[lang]) lang = i;
    if (lang == MANDARIN) {
      float mass = 0;
      for (uint32_t i : {9,10,11,28}) mass += std::exp(logits[i]-logits[lang]);
      if (1.f/mass < .6f) return {};
      language = SYM_DICTATION_MANDARIN;
    } else if (lang == ENGLISH) language = SYM_DICTATION_ENGLISH;
    else return {};
    append({lang,26});
    const uint32_t rows = lang == MANDARIN ? model.primary : model.h.vocab;
    std::string text;
    size_t checked = 0;
    SpeechUtf8 prefix;
    auto piece = [&](uint32_t i) {
      return std::string_view(model.pieces+model.offsets[i],model.offsets[i+1]-model.offsets[i]);
    };
    for (uint32_t t=0; t<LIMIT; ++t) {
      interrupt();
      head(rows);
      auto top = std::max_element(logits.begin()+32,logits.begin()+rows);
      if (!prefix.left && *top <= logits[END]) return text;
      auto token = uint32_t(top-logits.begin());
      const bool last = t+1 == LIMIT;
      if (!prefix.accept(piece(token),last)) {
        // Only scan alternatives when the top label is illegal. Byte fallback
        // for rare names may need a continuation outside the Mandarin subset.
        const uint32_t count = prefix.left ? model.h.vocab : rows;
        if (count != rows) head(count);
        float best = prefix.left ? -INFINITY : logits[END];
        token = END;
        SpeechUtf8 next;
        for (uint32_t i=32; i<count; ++i) {
          if (logits[i] <= best) continue;
          SpeechUtf8 candidate = prefix;
          if (candidate.accept(piece(i),last)) {
            token = i;
            next = candidate;
            best = logits[i];
          }
        }
        if (token == END) {
          if (prefix.left) {
            language = SYM_DICTATION_OTHER;
            return {};
          }
          return text;
        }
        prefix = next;
      }
      if (review && !prefix.left) {
        // The greedy reader already computed these logits. Only consider
        // runners-up from the same head, never rescore the transcript.
        uint32_t second = END, third = END;
        const float threshold = logits[token]-SpeechReview::gap;
        for (uint32_t i=32; i<rows; ++i) {
          if (i==token || logits[i]<threshold || logits[i]<=logits[third]) continue;
          if (logits[i]>logits[second]) {
            third = second;
            second = i;
          } else third = i;
        }
        if (second!=END) review->offer(text.size(),piece(token),piece(second));
        if (third!=END) review->offer(text.size(),piece(token),piece(third));
      }
      text.append(piece(token));
      // A token can split a code point. Screen each complete UTF-8 span
      // once before paying for another decoder step.
      if (check_text && !prefix.left) {
        if (!check_text(language,std::string_view(text).substr(checked))) return {};
        checked = text.size();
      }
      append({token});
    }
    stop = SYM_TOKEN_BUDGET;
    return text;
  }
};
}  // namespace songyan::mobile::dictation

struct sym_dictation {
  songyan::mobile::dictation::Model model;
  std::unique_ptr<songyan::mobile::Acoustic> encoder;
};

extern "C" int sym_dictation_open(const char* decoder,const char* encoder,sym_dictation** out) {
  if (!decoder || !encoder || !out) return SYM_INVALID;
  *out = nullptr;
  try {
    auto net = std::make_unique<sym_dictation>();
    int rc = net->model.open(decoder);
    if (!rc) rc = songyan::mobile::open_acoustic(net->model.h,encoder,net->encoder);
    if (rc) return rc;
    *out = net.release();
    return SYM_OK;
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}

extern "C" void sym_dictation_close(sym_dictation* model) { delete model; }

namespace songyan::mobile::dictation {
Prefix::Prefix() = default;
Prefix::~Prefix() = default;

void Prefix::invalidate() {
  decoder.reset();
  screened = 0;
  mode = Mode::reject;
}

void Prefix::prefill(sym_dictation* model, const Check& check) {
  const auto input = completed();
  const uint32_t n = uint32_t(input.size()/D);
  if (screened != n) {
    const auto next = check(input.data(),n);
    if (next != mode) decoder.reset();
    screened = n;
    mode = next;
  }
  if (mode == Mode::reject) return;
  if (!decoder) {
    // Reserve the largest possible window. Only written KV pages turn dirty.
    decoder = std::make_unique<Decode>(model->model,35*13,mode == Mode::mandarin);
  }
  decoder->warm(input.data(),n);
}
}  // namespace songyan::mobile::dictation

std::unique_ptr<songyan::mobile::dictation::Prefix>
songyan::mobile::dictation::create_prefix(sym_dictation* model) {
  return model->encoder->prefix();
}

int songyan::mobile::dictation::read_screened(sym_dictation* model, const float* pcm, uint32_t samples,
                                             std::string& text, int& stop,
                                             int& language, const Check& check, SpeechInterrupt interrupt,
                                             SpeechReview* review, std::unique_ptr<Prefix> prefix,
                                             const CheckText& check_text) {
  stop = SYM_EOS;
  language = SYM_DICTATION_OTHER;
  struct Release {
    Acoustic& encoder;
    ~Release() { encoder.clear(); }
  } release{*model->encoder};
  const int result = prefix ? prefix->finish(pcm,samples,interrupt)
                            : model->encoder->prepare(pcm,samples,interrupt);
  if (result) return result;
  uint32_t n;
  const auto* frames = model->encoder->projected(n);
  // Screen before allocating decoder KV and reuse the projected audio on acceptance.
  const Mode mode = check(frames,n);
  if (mode == Mode::reject) return SYM_OK;
  std::unique_ptr<Decode> run;
  if (prefix && prefix->decoder && prefix->mode == mode) {
    run = std::move(prefix->decoder);
    const auto valid = std::size(Decode::prompt)+(prefix->retained/TILE)*TILE;
    run->length = std::min(run->length,uint32_t(valid));
  }
  prefix.reset();
  if (!run) run = std::make_unique<Decode>(model->model,n,mode == Mode::mandarin && samples>=15*16000);
  text = run->read(frames,n,stop,language,interrupt,review,check_text);
  return SYM_OK;
}

extern "C" int sym_dictation_read(sym_dictation* model,const float* pcm,uint32_t samples,
                                   int use_update,char* text,size_t capacity,int* stop,int* language) {
  if (!model || !pcm || !text || !stop || !language || samples < 400 || samples > 35*16000)
    return SYM_INVALID;
  try {
    std::string words;
    using songyan::mobile::dictation::Mode;
    int rc = songyan::mobile::dictation::read_screened(model,pcm,samples,words,*stop,*language,
        [use_update](const float*, uint32_t) { return use_update ? Mode::mandarin : Mode::base; });
    if (rc) return rc;
    if (words.size()>capacity) return SYM_LIMIT;
    std::memcpy(text,words.data(),words.size());
    return int(words.size());
  } catch (const std::bad_alloc&) { return SYM_MEMORY; }
}
