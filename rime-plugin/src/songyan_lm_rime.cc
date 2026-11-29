// Thin librime plugin bridging SongyanLM (.sylm) into Songyan iOS & Android.
//
// Invariants enforced:
//   1. Process-wide singleton model + session owned strictly by the Rime engine serial thread.
//   2. Fail-closed: unloaded, disabled (password / no-personalized-learning), or coalesced
//      (pending_keys > 0) immediately passes through upstream Rime candidates untouched.
//   3. Preserves original rime::an<rime::Candidate> pointers so UserDictionary learning and
//      .userdb.txt backup/merge stay 100% intact.
//   4. Span grouping: reranks ONLY within candidates covering the exact same [start, end)
//      input span, never mixing full sentences with single-character fallbacks.

#include "songyan_lm_rime.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include <rime/candidate.h>
#include <rime/component.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/deployer.h>
#include <rime/engine.h>
#include <rime/filter.h>
#include <rime/gear/grammar.h>
#include <rime/key_event.h>
#include <rime/processor.h>
#include <rime/registry.h>
#include <rime/schema.h>
#include <rime/segmentation.h>
#include <rime/service.h>
#include <rime/translation.h>
#include <rime/translator.h>
#include <rime_api.h>
#include <filesystem>
#include <memory>
#ifdef RB_WITH_GRAMMAR
#include <octagram.h>
#endif

namespace {

constexpr size_t kMaxRerankCandidates = 16;
constexpr int kPredictBeamWidth = 6;
constexpr int kPredictMaxSteps = 2;
constexpr int kPredictMaxCandidates = 24;
constexpr size_t kMaxContextBytes = 288;  // ~96 UTF-8 CJK characters
// Gentle prior preserving Rime/UserDictionary top-rank preference when LM scores are tied.
constexpr float kRimeRankPriorWeight = 0.25f;

struct GlobalLmState {
  sylm_model_t* model = nullptr;
  sylm_session_t* session = nullptr;
  SygrModel* grammar = nullptr;
#ifdef RB_WITH_GRAMMAR
  std::unique_ptr<rime::OctagramComponent> octagram_factory;
#endif
  std::atomic<bool> enabled{true};
  std::atomic<bool> prediction_enabled{true};
  std::atomic<int> pending_keys{0};
  std::string context_utf8;
  std::vector<std::string> last_predictions;
  size_t last_commit_history_size = 0;
  std::string last_commit_text;
};

GlobalLmState& state() {
  static GlobalLmState s;
  return s;
}

void TrimUtf8Prefix(std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return;
  size_t cut = s.size() - max_bytes;
  // Advance past UTF-8 continuation bytes so we never split a code point.
  while (cut < s.size() && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) {
    ++cut;
  }
  s.erase(0, cut);
}

bool ParseBoolProperty(const std::string& val, bool default_val) {
  if (val == "0" || val == "false" || val == "False" || val == "FALSE" ||
      val == "off" || val == "no") {
    return false;
  }
  if (val == "1" || val == "true" || val == "True" || val == "TRUE" ||
      val == "on" || val == "yes") {
    return true;
  }
  return default_val;
}

// Standard Rime property channel so any desktop/mobile Rime frontend can pass exact
// text-before-cursor and privacy/prediction flags via `RimeSetProperty` without linking
// against songyan_lm_rime.h.
void ApplyContextProperty(rime::Context* ctx, const std::string& prop) {
  if (!ctx) return;
  if (prop == "songyan_lm.context") {
    const std::string val = ctx->get_property(prop);
    sylm_rime_set_context(val.data(), val.size());
  } else if (prop == "songyan_lm.enabled") {
    const bool en = ParseBoolProperty(ctx->get_property(prop), true);
    sylm_rime_set_enabled(en ? 1 : 0);
    if (!en) {
      sylm_rime_trim_memory();
    }
  } else if (prop == "songyan_lm.prediction") {
    const bool pred = ParseBoolProperty(ctx->get_property(prop), true);
    sylm_rime_set_prediction_enabled(pred ? 1 : 0);
  }
}

void SyncInitialProperties(rime::Context* ctx) {
  if (!ctx) return;
  const auto& props = ctx->properties();
  if (props.count("songyan_lm.enabled")) ApplyContextProperty(ctx, "songyan_lm.enabled");
  if (props.count("songyan_lm.prediction")) ApplyContextProperty(ctx, "songyan_lm.prediction");
  if (props.count("songyan_lm.context")) ApplyContextProperty(ctx, "songyan_lm.context");
}

// Zero-code fallback context tracker: appends newly committed text from librime's own
// CommitHistory exactly once per commit, even when songyan_lm_predictor is disabled or absent.
// If the host frontend later pushes ground-truth cursor text via RimeSetProperty("songyan_lm.context")
// or sylm_rime_set_context(), that cleanly replaces st.context_utf8.
void SyncCommitHistory(rime::Context* ctx) {
  if (!ctx) return;
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return;
  const auto& history = ctx->commit_history();
  if (history.empty()) return;
  const auto& last = history.back();
  if (history.size() == st.last_commit_history_size && last.text == st.last_commit_text) {
    return;
  }
  st.last_commit_history_size = history.size();
  st.last_commit_text = last.text;
  if (last.text.empty() || last.type == "raw" || last.type == "thru") {
    return;
  }
  st.context_utf8.append(last.text);
  TrimUtf8Prefix(st.context_utf8, kMaxContextBytes);
  sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

// Allows any desktop/mobile Rime frontend (Squirrel, Weasel, fcitx5-rime, ibus-rime, Trime,
// Hamster, Songyan) to load a .sylm model purely from schema YAML (`songyan_lm/model: xxx.sylm`)
// without requiring host-app C API calls. Host apps may still call sylm_rime_load_model() directly.
void MaybeAutoLoadFromSchema(const rime::Ticket& ticket) {
  if (state().session != nullptr || !ticket.schema || !ticket.schema->config()) return;
  std::string model_spec;
  if (!ticket.schema->config()->GetString("songyan_lm/model", &model_spec) || model_spec.empty()) {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path p(model_spec);
  if (p.is_absolute() && fs::is_regular_file(p, ec)) {
    sylm_rime_load_model(p.string().c_str());
    return;
  }
  auto& deployer = rime::Service::instance().deployer();
  fs::path user_candidate = deployer.user_data_dir / p;
  if (fs::is_regular_file(user_candidate, ec)) {
    sylm_rime_load_model(user_candidate.string().c_str());
    return;
  }
  fs::path shared_candidate = deployer.shared_data_dir / p;
  if (fs::is_regular_file(shared_candidate, ec)) {
    sylm_rime_load_model(shared_candidate.string().c_str());
  }
}

class RerankedTranslation : public rime::Translation {
 public:
  RerankedTranslation(std::vector<rime::an<rime::Candidate>> head,
                      rime::an<rime::Translation> tail)
      : head_(std::move(head)), tail_(std::move(tail)) {
    AdvanceIfNeeded();
  }

  bool Next() override {
    if (exhausted()) return false;
    if (idx_ < head_.size()) {
      ++idx_;
      AdvanceIfNeeded();
      return !exhausted();
    }
    if (tail_ && tail_->Next()) {
      return true;
    }
    set_exhausted(true);
    return false;
  }

  rime::an<rime::Candidate> Peek() override {
    if (exhausted()) return nullptr;
    if (idx_ < head_.size()) return head_[idx_];
    return tail_ ? tail_->Peek() : nullptr;
  }

 private:
  void AdvanceIfNeeded() {
    if (idx_ >= head_.size()) {
      if (!tail_ || tail_->exhausted()) {
        set_exhausted(true);
      }
    }
  }

  std::vector<rime::an<rime::Candidate>> head_;
  rime::an<rime::Translation> tail_;
  size_t idx_ = 0;
};

class SongyanLmFilter : public rime::Filter {
 public:
  explicit SongyanLmFilter(const rime::Ticket& ticket) : rime::Filter(ticket) {
    MaybeAutoLoadFromSchema(ticket);
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      commit_conn_ = ctx->commit_notifier().connect([](rime::Context* c) {
        SyncCommitHistory(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop);
          });
    }
  }

  ~SongyanLmFilter() override {
    commit_conn_.disconnect();
    prop_conn_.disconnect();
  }

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* /*candidates*/) override {
    auto& st = state();
    if (!translation || translation->exhausted() || !st.session ||
        !st.enabled.load(std::memory_order_acquire) ||
        st.pending_keys.load(std::memory_order_acquire) > 0) {
      return translation;
    }
    if (engine_ && engine_->context()) {
      SyncCommitHistory(engine_->context());
    }

    // Pull top-K candidates while keeping original rime::an<Candidate> pointers intact.
    std::vector<rime::an<rime::Candidate>> pool;
    pool.reserve(kMaxRerankCandidates);
    while (!translation->exhausted() && pool.size() < kMaxRerankCandidates) {
      auto cand = translation->Peek();
      if (cand) pool.push_back(cand);
      translation->Next();
    }
    if (pool.size() <= 1) {
      return rime::New<RerankedTranslation>(std::move(pool), translation);
    }

    // Group contiguous/matching [start, end) spans and rerank within each span group.
    struct SpanGroup {
      size_t start;
      size_t end;
      std::vector<size_t> indices;
    };
    std::vector<SpanGroup> groups;
    for (size_t i = 0; i < pool.size(); ++i) {
      size_t s = pool[i]->start();
      size_t e = pool[i]->end();
      bool placed = false;
      for (auto& g : groups) {
        if (g.start == s && g.end == e) {
          g.indices.push_back(i);
          placed = true;
          break;
        }
      }
      if (!placed) {
        groups.push_back({s, e, {i}});
      }
    }

    std::vector<rime::an<rime::Candidate>> reranked;
    reranked.reserve(pool.size());

    for (auto& g : groups) {
      if (g.indices.size() <= 1) {
        reranked.push_back(pool[g.indices[0]]);
        continue;
      }
      std::vector<std::string> texts;
      std::vector<const char*> cstrs;
      texts.reserve(g.indices.size());
      cstrs.reserve(g.indices.size());
      for (size_t idx : g.indices) {
        texts.push_back(pool[idx]->text());
        cstrs.push_back(texts.back().c_str());
      }
      std::vector<float> lm_scores(g.indices.size(), -1e9f);
      if (sylm_score_candidates(st.session, cstrs.data(), cstrs.size(), lm_scores.data(),
                                /*length_norm=*/0) != 0) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      std::vector<std::pair<float, size_t>> scored;
      scored.reserve(g.indices.size());
      for (size_t rank = 0; rank < g.indices.size(); ++rank) {
        float blended = lm_scores[rank] - kRimeRankPriorWeight * static_cast<float>(rank);
        scored.push_back({blended, g.indices[rank]});
      }
      std::stable_sort(scored.begin(), scored.end(),
                       [](const auto& a, const auto& b) { return a.first > b.first; });
      for (const auto& item : scored) {
        reranked.push_back(pool[item.second]);
      }
    }

    return rime::New<RerankedTranslation>(std::move(reranked), translation);
  }

 private:
  rime::connection commit_conn_;
  rime::connection prop_conn_;
};

// Native Rime processor mirroring librime-predict's Predictor: listens to commit/context updates
// and opens a standard `prediction` + `placeholder` segment so Songyan's own CandidateBrowser,
// paging, expanded drawer, and dismiss/select flow handle neural predictions with zero parallel UI.
class SongyanLmPredictor : public rime::Processor {
 public:
  explicit SongyanLmPredictor(const rime::Ticket& ticket) : rime::Processor(ticket) {
    MaybeAutoLoadFromSchema(ticket);
    if (ticket.schema && ticket.schema->config()) {
      bool cfg_pred = true;
      if (ticket.schema->config()->GetBool("songyan_lm/prediction", &cfg_pred)) {
        schema_prediction_enabled_ = cfg_pred;
      }
    }
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      select_conn_ = ctx->select_notifier().connect([this](rime::Context*) {
        last_action_ = kSelect;
      });
      update_conn_ = ctx->update_notifier().connect([this](rime::Context* c) {
        OnContextUpdate(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop);
          });
    }
  }

  ~SongyanLmPredictor() override {
    select_conn_.disconnect();
    update_conn_.disconnect();
    prop_conn_.disconnect();
  }

  rime::ProcessResult ProcessKeyEvent(const rime::KeyEvent& key_event) override {
    if (!engine_) return rime::kNoop;
    const int keycode = key_event.keycode();
    if (keycode == XK_BackSpace || keycode == XK_Escape) {
      last_action_ = kDelete;
      state().last_predictions.clear();
      auto* ctx = engine_->context();
      if (ctx && !ctx->composition().empty() &&
          ctx->composition().back().HasTag("prediction")) {
        ctx->Clear();
        return rime::kAccepted;
      }
    } else {
      last_action_ = kUnspecified;
    }
    return rime::kNoop;
  }

 private:
  enum Action { kUnspecified, kSelect, kDelete };

  void OnContextUpdate(rime::Context* ctx) {
    auto& st = state();
    if (self_updating_ || !ctx || !st.session ||
        !st.enabled.load(std::memory_order_acquire) ||
        !st.prediction_enabled.load(std::memory_order_acquire) ||
        !schema_prediction_enabled_ ||
        !ctx->composition().empty() ||
        ctx->get_option("ascii_mode") ||
        last_action_ == kDelete) {
      return;
    }
    if (ctx->commit_history().empty()) {
      return;
    }
    const auto& last_commit = ctx->commit_history().back();
    if (last_commit.text.empty() || last_commit.type == "punct" ||
        last_commit.type == "raw" || last_commit.type == "thru") {
      SyncCommitHistory(ctx);
      st.last_predictions.clear();
      return;
    }

    SyncCommitHistory(ctx);

    sylm_prediction_t raw[kPredictMaxCandidates];
    int n = sylm_predict_next(st.session, kPredictBeamWidth, kPredictMaxSteps,
                              kPredictMaxCandidates, raw);
    st.last_predictions.clear();
    if (n <= 0) return;
    st.last_predictions.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (raw[i].text[0] != '\0') {
        st.last_predictions.emplace_back(raw[i].text);
      }
    }
    if (st.last_predictions.empty()) return;

    const size_t end = ctx->input().length();
    rime::Segment segment(end, end);
    segment.tags.insert("prediction");
    segment.tags.insert("placeholder");
    ctx->composition().AddSegment(segment);
    ctx->composition().back().tags.erase("raw");

    self_updating_ = true;
    ctx->update_notifier()(ctx);
    self_updating_ = false;
  }

  rime::connection select_conn_;
  rime::connection update_conn_;
  rime::connection prop_conn_;
  Action last_action_ = kUnspecified;
  bool self_updating_ = false;
  bool schema_prediction_enabled_ = true;
};

class SongyanLmPredictTranslator : public rime::Translator {
 public:
  explicit SongyanLmPredictTranslator(const rime::Ticket& ticket) : rime::Translator(ticket) {}

  rime::an<rime::Translation> Query(const std::string& /*input*/,
                                    const rime::Segment& segment) override {
    auto& st = state();
    if (!segment.HasTag("prediction") || st.last_predictions.empty() ||
        !st.enabled.load(std::memory_order_acquire)) {
      return nullptr;
    }
    auto translation = rime::New<rime::FifoTranslation>();
    const size_t end = segment.end;
    for (const auto& text : st.last_predictions) {
      translation->Append(rime::New<rime::SimpleCandidate>("prediction", end, end, text));
    }
    return translation;
  }
};

// Unified Grammar dispatcher enforcing strict mutual exclusion between Songyan Grammar (.sygr)
// and librime-octagram (.gram):
//   - If `songyan_grammar/model` is configured (or `grammar/language` ends with `.sygr`, or a
//     .sygr model was hot-loaded via JNI while `grammar/language` is empty), runs sygr_query()
//     exclusively and NEVER instantiates octagram.
//   - Otherwise, if a standard `.gram` language is configured and octagram is registered,
//     delegates exclusively to octagram and skips .sygr.
class SongyanGrammarComponent : public rime::Grammar {
 public:
  explicit SongyanGrammarComponent(rime::Config* config) {
    auto& st = state();
    std::string sygr_model;
    std::string octagram_lang;
    if (config) {
      config->GetString("songyan_grammar/model", &sygr_model);
      config->GetString("grammar/language", &octagram_lang);
      if (sygr_model.empty() && octagram_lang.size() > 5 &&
          octagram_lang.compare(octagram_lang.size() - 5, 5, ".sygr") == 0) {
        sygr_model = octagram_lang;
        octagram_lang.clear();
      }
    }

    if (!sygr_model.empty()) {
      use_sygr_ = true;
      if (!st.grammar) {
        std::filesystem::path p(sygr_model);
        if (!p.is_absolute()) {
          auto& deployer = rime::Service::instance().deployer();
          std::filesystem::path user_p = deployer.user_data_dir / p;
          p = std::filesystem::exists(user_p) ? user_p : (deployer.shared_data_dir / p);
        }
        if (std::filesystem::exists(p)) {
          sylm_rime_load_grammar(p.string().c_str());
        }
      }
      return;
    }

    // Standard .gram configured -> delegate exclusively to octagram (mutual exclusion).
    if (!octagram_lang.empty()) {
#ifdef RB_WITH_GRAMMAR
      if (!st.octagram_factory) {
        st.octagram_factory = std::make_unique<rime::OctagramComponent>();
      }
      octagram_delegate_.reset(st.octagram_factory->Create(config));
      use_sygr_ = false;
      return;
#endif
    }

    // No octagram language configured: allow JNI hot-loaded .sygr when present.
    use_sygr_ = true;
  }

  double Query(const std::string& context, const std::string& word, bool is_rear) override {
    if (octagram_delegate_) {
      return octagram_delegate_->Query(context, word, is_rear);
    }
    auto& st = state();
    if (use_sygr_ && st.grammar) {
      return sygr_query(st.grammar, context.c_str(), word.c_str(), is_rear ? 1 : 0);
    }
    // Same neutral penalty as librime::Grammar::Evaluate when no grammar is active.
    return -13.815510557964274;
  }

 private:
  std::unique_ptr<rime::Grammar> octagram_delegate_;
  bool use_sygr_ = false;
};

void RegisterComponents() {
  auto& r = rime::Registry::instance();
  if (!r.Find("songyan_lm_filter")) {
    r.Register("songyan_lm_filter", new rime::Component<SongyanLmFilter>);
  }
  if (!r.Find("songyan_lm_predictor")) {
    r.Register("songyan_lm_predictor", new rime::Component<SongyanLmPredictor>);
  }
  if (!r.Find("songyan_lm_predict_translator")) {
    r.Register("songyan_lm_predict_translator",
               new rime::Component<SongyanLmPredictTranslator>);
  }
  if (!r.Find("songyan_grammar")) {
    r.Register("songyan_grammar", new rime::Component<SongyanGrammarComponent>);
  }
  // Register unified Grammar dispatcher (delegates to rime::Octagram when a .gram language
  // is configured, or runs .sygr exclusively when a .sygr model is active).
  r.Register("grammar", new rime::Component<SongyanGrammarComponent>);
}

}  // namespace

static void rime_songyan_lm_initialize() {
  RegisterComponents();
}

static void rime_songyan_lm_finalize() {
  sylm_rime_unload_model();
  sylm_rime_unload_grammar();
}

RIME_REGISTER_MODULE(songyan_lm)

extern "C" {

SYLM_API void sylm_rime_register_module(void) {
  rime_require_module_songyan_lm();
  RegisterComponents();
}

SYLM_API int sylm_rime_load_model(const char* sylm_path) {
  sylm_rime_unload_model();
  if (!sylm_path || sylm_path[0] == '\0') return -1;
  sylm_model_t* m = sylm_model_load_mmap(sylm_path);
  if (!m) return -2;
  sylm_session_t* s = sylm_session_create(m);
  if (!s) {
    sylm_model_free(m);
    return -3;
  }
  state().model = m;
  state().session = s;
  return 0;
}

SYLM_API void sylm_rime_unload_model(void) {
  auto& st = state();
  st.last_predictions.clear();
  st.context_utf8.clear();
  st.last_commit_history_size = 0;
  st.last_commit_text.clear();
  if (st.session) {
    sylm_session_free(st.session);
    st.session = nullptr;
  }
  if (st.model) {
    sylm_model_free(st.model);
    st.model = nullptr;
  }
}

SYLM_API int sylm_rime_is_loaded(void) {
  return (state().model != nullptr && state().session != nullptr) ? 1 : 0;
}

SYLM_API void sylm_rime_set_enabled(int enabled) {
  state().enabled.store(enabled != 0, std::memory_order_release);
  if (!enabled) {
    state().last_predictions.clear();
    state().context_utf8.clear();
  }
}

SYLM_API void sylm_rime_set_prediction_enabled(int enabled) {
  state().prediction_enabled.store(enabled != 0, std::memory_order_release);
  if (!enabled) {
    state().last_predictions.clear();
  }
}

SYLM_API void sylm_rime_set_pending_keys(int pending_keys) {
  state().pending_keys.store(pending_keys, std::memory_order_release);
}

SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  st.context_utf8.assign(utf8_before_cursor ? utf8_before_cursor : "", byte_len);
  TrimUtf8Prefix(st.context_utf8, kMaxContextBytes);
  return sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

SYLM_API void sylm_rime_trim_memory(void) {
  state().last_predictions.clear();
  state().context_utf8.clear();
  if (state().session) {
    sylm_session_trim_memory(state().session);
  }
}

SYLM_API int sylm_rime_predict_next(int beam_width, int max_steps, int top_k,
                                    sylm_prediction_t* out_preds) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  return sylm_predict_next(st.session, beam_width, max_steps, top_k, out_preds);
}

SYLM_API int sylm_rime_complete_prefix(const char* prefix_utf8, size_t prefix_len, int max_steps,
                                       int top_k, sylm_prediction_t* out_preds) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  return sylm_complete_prefix(st.session, prefix_utf8, prefix_len, max_steps, top_k, out_preds);
}

SYLM_API int sylm_rime_load_grammar(const char* sygr_path) {
  sylm_rime_unload_grammar();
  if (!sygr_path || sygr_path[0] == '\0') return -1;
  SygrModel* g = sygr_model_load_mmap(sygr_path);
  if (!g) return -2;
  state().grammar = g;
  return 0;
}

SYLM_API void sylm_rime_unload_grammar(void) {
  auto& st = state();
  if (st.grammar) {
    sygr_model_free(st.grammar);
    st.grammar = nullptr;
  }
}

}  // extern "C"
