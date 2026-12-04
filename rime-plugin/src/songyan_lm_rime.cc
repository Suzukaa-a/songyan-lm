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
#include <cmath>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rime/candidate.h>
#include <rime/component.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/deployer.h>
#include <rime/dict/dictionary.h>
#include <rime/engine.h>
#include <rime/filter.h>
#include <rime/gear/grammar.h>
#include <rime/gear/translator_commons.h>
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
constexpr float kRimeRankPriorWeight = 0.15f;
// Downweight Rime's cumulative multi-segment Sentence weight relative to SongyanLM so
// max_sentences alternatives can be promoted without double-counting edge/grammar penalties.
constexpr float kSentenceRimePriorWeight = 0.25f;
// Natural-log weight gap separating exact matches from heavily penalized typo corrections
// (librime kCorrectionCredibility = log(0.01) ≈ -4.605). Applied to non-sentence phrases only.
constexpr double kCorrectionWeightGap = 3.5;

struct GlobalLmState {
  sylm_model_t* model = nullptr;
  sylm_session_t* session = nullptr;
  SygrModel* grammar = nullptr;
#ifdef RB_WITH_GRAMMAR
  std::unique_ptr<rime::OctagramComponent> octagram_factory;
#endif
  std::atomic<bool> enabled{true};
  std::atomic<bool> prediction_enabled{true};
  // -1 = defer to schema YAML (default false), 0 = force off, 1 = force on.
  std::atomic<int> tier3_mode{-1};
  // -1 = defer to schema YAML (default false/sync), 0 = sync with margin gate, 1 = on-demand.
  std::atomic<int> tier3_on_demand_mode{-1};
  std::atomic<bool> tier3_trigger_armed{false};
  std::atomic<int> pending_keys{0};
  std::string context_utf8;
  std::vector<std::string> last_predictions;
  // Pointer to the CommitRecord already appended during the current commit_notifier dispatch,
  // preventing double-append when both SongyanLmFilter and SongyanLmPredictor are connected.
  const void* last_commit_record = nullptr;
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
void ApplyContextProperty(rime::Context* ctx, const std::string& prop,
                          bool allow_tier3_refresh = false) {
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
  } else if (prop == "songyan_lm.tier3") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || val == "auto" || val == "default") {
      sylm_rime_set_tier3_enabled(-1);
    } else {
      const bool t3 = ParseBoolProperty(val, false);
      sylm_rime_set_tier3_enabled(t3 ? 1 : 0);
    }
  } else if (prop == "songyan_lm.tier3_on_demand") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || val == "auto" || val == "default") {
      sylm_rime_set_tier3_on_demand(-1);
    } else {
      const bool od = ParseBoolProperty(val, false);
      sylm_rime_set_tier3_on_demand(od ? 1 : 0);
    }
  } else if (prop == "songyan_lm.tier3_trigger") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || !ParseBoolProperty(val, true)) {
      state().tier3_trigger_armed.store(false, std::memory_order_release);
    } else if (allow_tier3_refresh) {
      // Accept any truthy or monotonically increasing nonce token (e.g. "1", "2", ...),
      // arm one-shot Tier-3, and ask librime to rebuild the non-confirmed menu synchronously.
      sylm_rime_trigger_tier3_once();
      if (state().tier3_trigger_armed.load(std::memory_order_acquire) && ctx->IsComposing()) {
        ctx->RefreshNonConfirmedComposition();
      }
    }
  }
}

void SyncInitialProperties(rime::Context* ctx) {
  if (!ctx) return;
  const auto& props = ctx->properties();
  if (props.count("songyan_lm.enabled")) ApplyContextProperty(ctx, "songyan_lm.enabled");
  if (props.count("songyan_lm.prediction")) ApplyContextProperty(ctx, "songyan_lm.prediction");
  if (props.count("songyan_lm.tier3")) ApplyContextProperty(ctx, "songyan_lm.tier3");
  if (props.count("songyan_lm.tier3_on_demand")) {
    ApplyContextProperty(ctx, "songyan_lm.tier3_on_demand");
  }
  if (props.count("songyan_lm.tier3_trigger")) {
    ApplyContextProperty(ctx, "songyan_lm.tier3_trigger");
  }
  if (props.count("songyan_lm.context")) ApplyContextProperty(ctx, "songyan_lm.context");
}

// Appends a newly committed record from librime's commit_notifier() exactly once per commit.
// Never called speculatively during typing, so stale commits from an earlier input box cannot
// leak after the host frontend pushes empty cursor context via sylm_rime_set_context("").
void OnCommitFromNotifier(rime::Context* ctx) {
  if (!ctx) return;
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return;
  const auto& history = ctx->commit_history();
  if (history.empty()) return;
  const auto& last = history.back();
  const void* rec_ptr = static_cast<const void*>(&last);
  if (rec_ptr == st.last_commit_record) {
    return;
  }
  st.last_commit_record = rec_ptr;
  if (last.text.empty() || last.type == "raw" || last.type == "thru") {
    return;
  }
  st.context_utf8.append(last.text);
  TrimUtf8Prefix(st.context_utf8, kMaxContextBytes);
  sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

size_t CountUtf8Codepoints(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++n;
  }
  return n;
}

bool IsAuxCandidateType(const std::string& type) {
  return type == "completion" || type == "raw" || type == "punct" ||
         type == "echo" || type == "prediction";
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
    if (ticket.schema && ticket.schema->config()) {
      auto* cfg = ticket.schema->config();
      bool t3 = false;
      if (cfg->GetBool("songyan_lm/tier3", &t3)) {
        schema_tier3_enabled_ = t3;
      }
      bool t3_od = false;
      if (cfg->GetBool("songyan_lm/tier3_on_demand", &t3_od)) {
        schema_tier3_on_demand_ = t3_od;
      }
      int bw = 4;
      if (cfg->GetInt("songyan_lm/tier3_beam_width", &bw)) {
        tier3_beam_width_ = std::clamp(bw, 1, 8);
      }
      int tk = 4;
      if (cfg->GetInt("songyan_lm/tier3_top_k", &tk)) {
        tier3_top_k_ = std::clamp(tk, 1, tier3_beam_width_);
      } else {
        tier3_top_k_ = std::min(tier3_top_k_, tier3_beam_width_);
      }
      int min_s = 4;
      if (cfg->GetInt("songyan_lm/tier3_min_syllables", &min_s)) {
        tier3_min_syllables_ = std::clamp(min_s, 2, 16);
      }
      int max_s = 32;
      if (cfg->GetInt("songyan_lm/tier3_max_syllables", &max_s)) {
        tier3_max_syllables_ = std::clamp(max_s, 4, 48);
      }
      double po = 0.0;
      if (cfg->GetDouble("songyan_lm/tier3_prior_offset", &po) && std::isfinite(po)) {
        tier3_prior_offset_ = std::clamp(po, -10.0, 2.0);
      }
      double sm = 2.5;
      if (cfg->GetDouble("songyan_lm/tier3_sync_margin", &sm) && std::isfinite(sm)) {
        tier3_sync_margin_ = std::clamp(sm, 0.0, 20.0);
      }
      double min_avg = -3.2;
      if (cfg->GetDouble("songyan_lm/tier3_sync_min_avg_lm", &min_avg) && std::isfinite(min_avg)) {
        tier3_sync_min_avg_lm_ = std::clamp(min_avg, -15.0, 0.0);
      }
    }
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      commit_conn_ = ctx->commit_notifier().connect([this](rime::Context* c) {
        last_tier3_input_.clear();
        OnCommitFromNotifier(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop, /*allow_tier3_refresh=*/true);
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
    st.last_commit_record = nullptr;

    // Pull top-K candidates while keeping original rime::an<Candidate> pointers intact.
    std::vector<rime::an<rime::Candidate>> pool;
    pool.reserve(kMaxRerankCandidates + 4);
    while (!translation->exhausted() && pool.size() < kMaxRerankCandidates) {
      auto cand = translation->Peek();
      if (cand) pool.push_back(cand);
      translation->Next();
    }
    if (pool.empty()) {
      return rime::New<RerankedTranslation>(std::move(pool), translation);
    }
    const bool tier3_active = IsTier3Active();
    if (pool.size() == 1 && !tier3_active) {
      return rime::New<RerankedTranslation>(std::move(pool), translation);
    }

    // Group by [start, end), auxiliary/completion status, sentence-vs-phrase kind, and
    // character length so incomplete abbreviations, different-length candidates, and
    // multi-segment Sentences (whose cumulative Poet weights live on a different scale than
    // single-word Phrases) never collide or jump ahead of Rime's exact matches.
    struct SpanGroup {
      size_t start;
      size_t end;
      bool is_aux;
      bool is_sentence;
      size_t char_len;
      std::vector<size_t> indices;
    };
    std::vector<SpanGroup> groups;
    for (size_t i = 0; i < pool.size(); ++i) {
      size_t s = pool[i]->start();
      size_t e = pool[i]->end();
      bool aux = IsAuxCandidateType(pool[i]->type());
      auto genuine = rime::Candidate::GetGenuineCandidate(pool[i]);
      bool is_sent = (genuine && genuine->type() == "sentence");
      size_t clen = CountUtf8Codepoints(pool[i]->text());
      bool placed = false;
      for (auto& g : groups) {
        if (g.start == s && g.end == e && g.is_aux == aux &&
            g.is_sentence == is_sent && g.char_len == clen) {
          g.indices.push_back(i);
          placed = true;
          break;
        }
      }
      if (!placed) {
        groups.push_back({s, e, aux, is_sent, clen, {i}});
      }
    }

    std::vector<rime::an<rime::Candidate>> reranked;
    reranked.reserve(pool.size() + 4);
    const std::string cur_input =
        (engine_ && engine_->context()) ? engine_->context()->input() : std::string();
    if (!last_tier3_input_.empty() && cur_input != last_tier3_input_) {
      last_tier3_input_.clear();
    }
    const bool tier3_on_demand = IsTier3OnDemand();
    bool tier3_ran = false;

    for (auto& g : groups) {
      if (g.is_aux) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      const bool tier3_eligible =
          tier3_active && !tier3_ran && g.is_sentence && !g.indices.empty() &&
          g.char_len >= static_cast<size_t>(tier3_min_syllables_) &&
          g.char_len <= static_cast<size_t>(tier3_max_syllables_);

      if (g.indices.size() <= 1 && !tier3_eligible) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      // Extract Rime's natural-log Phrase weight (includes dict freq, userdb, grammar, and
      // typo-correction penalties like kCorrectionCredibility = -4.605) so typo-corrected
      // candidates never jump ahead of exact matches.
      const size_t orig_rime_count = g.indices.size();
      std::vector<double> rime_weights(orig_rime_count, 0.0);
      bool has_phrase_weights = false;
      double top_weight = -1e18;
      for (size_t rank = 0; rank < orig_rime_count; ++rank) {
        auto genuine = rime::Candidate::GetGenuineCandidate(pool[g.indices[rank]]);
        auto phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
        if (phrase) {
          has_phrase_weights = true;
          rime_weights[rank] = phrase->weight();
          if (rime_weights[rank] > top_weight) {
            top_weight = rime_weights[rank];
          }
        }
      }

      // Split non-sentence phrases into exact-match tier vs heavily penalized fallback tier
      // (e.g. typo corrections) when Phrase weights are present, preserving tier order.
      // Sentence candidates accumulate per-segment edge penalties whose spread easily exceeds
      // kCorrectionWeightGap without any typo, so keep sentences in a single tier.
      std::vector<size_t> tiers[2];
      for (size_t rank = 0; rank < orig_rime_count; ++rank) {
        int tier = (!g.is_sentence && has_phrase_weights &&
                    (top_weight - rime_weights[rank]) >= kCorrectionWeightGap)
                       ? 1
                       : 0;
        tiers[tier].push_back(rank);
      }

      for (int t = 0; t < 2; ++t) {
        const auto& tier_ranks = tiers[t];
        if (tier_ranks.empty()) continue;

        const bool can_tier3 = (t == 0 && tier3_eligible);
        if (tier_ranks.size() == 1 && !can_tier3) {
          reranked.push_back(pool[g.indices[tier_ranks[0]]]);
          continue;
        }

        // 1. Score existing Rime candidates first (fast incremental cand_pool KV-cache).
        std::vector<std::string> texts;
        std::vector<const char*> cstrs;
        texts.reserve(tier_ranks.size());
        cstrs.reserve(tier_ranks.size());
        for (size_t rank : tier_ranks) {
          texts.push_back(pool[g.indices[rank]]->text());
          cstrs.push_back(texts.back().c_str());
        }
        std::vector<float> lm_scores(tier_ranks.size(), -1e9f);
        if (sylm_score_candidates(st.session, cstrs.data(), cstrs.size(), lm_scores.data(),
                                  /*length_norm=*/0) != 0) {
          for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
          continue;
        }

        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(tier_ranks.size() + 4);
        float best_blended = -1e30f;
        float second_blended = -1e30f;
        float best_lm = -1e30f;
        for (size_t k = 0; k < tier_ranks.size(); ++k) {
          size_t rank = tier_ranks[k];
          float w_prior = 0.0f;
          if (has_phrase_weights) {
            float rel_w = static_cast<float>(rime_weights[rank] - top_weight);
            w_prior = g.is_sentence ? (kSentenceRimePriorWeight * rel_w) : rel_w;
          }
          float blended =
              lm_scores[k] + w_prior - kRimeRankPriorWeight * static_cast<float>(k);
          scored.push_back({blended, g.indices[rank]});
          if (blended > best_blended) {
            second_blended = best_blended;
            best_blended = blended;
            best_lm = lm_scores[k];
          } else if (blended > second_blended) {
            second_blended = blended;
          }
        }

        // 2. Decide whether to invoke Tier-3 supplemental generation (zero threads in filter):
        //    - on_demand (mobile): fire only on explicit host pause trigger or same-input reuse.
        //    - sync (desktop): skip when Tier-1 already has a clear, high-confidence top-1 margin.
        if (can_tier3) {
          bool should_run = false;
          if (tier3_on_demand) {
            bool armed = st.tier3_trigger_armed.exchange(false, std::memory_order_acq_rel);
            bool same_input_reuse = (!cur_input.empty() && cur_input == last_tier3_input_);
            should_run = armed || same_input_reuse;
          } else {
            bool high_conf = (tier_ranks.size() >= 2) && (tier3_sync_margin_ > 0.0) &&
                             ((best_blended - second_blended) >=
                              static_cast<float>(tier3_sync_margin_)) &&
                             ((best_lm / static_cast<float>(g.char_len)) >=
                              static_cast<float>(tier3_sync_min_avg_lm_));
            should_run = !high_conf;
          }
          if (should_run) {
            tier3_ran = true;
            if (tier3_on_demand && !cur_input.empty()) {
              last_tier3_input_ = cur_input;
            }
            const size_t before_sz = g.indices.size();
            MaybeSupplementTier3(st.session, g.start, g.end, g.char_len, g.indices, pool);
            const size_t n_added = g.indices.size() - before_sz;
            if (n_added > 0) {
              std::vector<std::string> add_texts;
              std::vector<const char*> add_cstrs;
              add_texts.reserve(n_added);
              add_cstrs.reserve(n_added);
              for (size_t a = 0; a < n_added; ++a) {
                add_texts.push_back(pool[g.indices[before_sz + a]]->text());
                add_cstrs.push_back(add_texts.back().c_str());
              }
              std::vector<float> add_lm(n_added, -1e9f);
              if (sylm_score_candidates(st.session, add_cstrs.data(), n_added, add_lm.data(),
                                        /*length_norm=*/0) == 0) {
                for (size_t a = 0; a < n_added; ++a) {
                  size_t pool_idx = g.indices[before_sz + a];
                  float w_prior = 0.0f;
                  if (has_phrase_weights) {
                    auto genuine = rime::Candidate::GetGenuineCandidate(pool[pool_idx]);
                    if (auto ph = std::dynamic_pointer_cast<rime::Phrase>(genuine)) {
                      float rel_w = static_cast<float>(ph->weight() - top_weight);
                      w_prior = kSentenceRimePriorWeight * rel_w;
                    }
                  }
                  float blended = add_lm[a] + w_prior -
                                  kRimeRankPriorWeight * static_cast<float>(orig_rime_count);
                  scored.push_back({blended, pool_idx});
                }
              }
            }
          }
        }

        std::stable_sort(scored.begin(), scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& item : scored) {
          reranked.push_back(pool[item.second]);
        }
      }
    }

    return rime::New<RerankedTranslation>(std::move(reranked), translation);
  }

 private:
  bool IsTier3Active() const {
    int mode = state().tier3_mode.load(std::memory_order_acquire);
    if (mode == 0) return false;
    if (mode == 1) return true;
    return schema_tier3_enabled_;
  }

  bool IsTier3OnDemand() const {
    int mode = state().tier3_on_demand_mode.load(std::memory_order_acquire);
    if (mode == 0) return false;
    if (mode == 1) return true;
    return schema_tier3_on_demand_;
  }

  bool EnsureDictionaryLoaded() {
    if (dict_attempted_) return dict_ != nullptr && dict_->loaded();
    dict_attempted_ = true;
    if (!engine_) return false;
    auto* comp = rime::Dictionary::Require("dictionary");
    if (!comp) return false;
    rime::Ticket dict_ticket(engine_, "translator");
    dict_.reset(comp->Create(dict_ticket));
    if (dict_ && !dict_->Load()) {
      dict_.reset();
    }
    return dict_ != nullptr && dict_->loaded();
  }

  const std::string& GetAllowedCharsForSyllableId(rime::SyllableId sid) {
    auto it = sid_chars_cache_.find(sid);
    if (it != sid_chars_cache_.end()) return it->second;
    std::string chars;
    std::unordered_set<std::string> seen;
    for (const auto& table : dict_->tables()) {
      if (!table || !table->IsOpen()) continue;
      rime::TableAccessor a = table->QueryWords(sid);
      while (!a.exhausted()) {
        if (const auto* e = a.entry()) {
          std::string txt = table->GetEntryText(*e);
          if (CountUtf8Codepoints(txt) == 1 && seen.insert(txt).second) {
            chars.append(txt);
          }
        }
        a.Next();
      }
    }
    auto [ins_it, _] = sid_chars_cache_.emplace(sid, std::move(chars));
    return ins_it->second;
  }

  // Runs Tier-3 constrained pinyin-to-hanzi generation for a multi-segment Sentence group using
  // canonical SyllableIds from Rime's Phrase::code() (works identically for full pinyin and all
  // double-pinyin layouts) and appends only genuinely novel candidates into `pool` / `indices`.
  void MaybeSupplementTier3(sylm_session_t* session, size_t span_start, size_t span_end,
                            size_t char_len, std::vector<size_t>& indices,
                            std::vector<rime::an<rime::Candidate>>& pool) {
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[indices[0]]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match() || !EnsureDictionaryLoaded()) return;
    if (dict_->tables().empty() || !dict_->primary_table()) return;

    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return;

    std::vector<std::string> syl_strs;
    std::vector<const char*> syl_ptrs;
    std::vector<const char*> allow_ptrs;
    syl_strs.reserve(code.size());
    syl_ptrs.reserve(code.size());
    allow_ptrs.reserve(code.size());
    for (rime::SyllableId sid : code) {
      std::string syl = dict_->primary_table()->GetSyllableById(sid);
      if (syl.empty()) return;
      const std::string& allowed = GetAllowedCharsForSyllableId(sid);
      if (allowed.empty()) return;
      syl_strs.push_back(std::move(syl));
      allow_ptrs.push_back(allowed.c_str());
    }
    for (const auto& s : syl_strs) syl_ptrs.push_back(s.c_str());

    sylm_hypothesis_t hyps[8] = {};
    int n_hyps = sylm_generate_from_pinyin(session, syl_ptrs.data(), allow_ptrs.data(),
                                           syl_ptrs.size(), tier3_beam_width_, tier3_top_k_, hyps);
    if (n_hyps <= 0) return;

    double min_weight = top_phrase->weight();
    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2);
    for (size_t idx : indices) {
      existing.insert(pool[idx]->text());
      auto g = rime::Candidate::GetGenuineCandidate(pool[idx]);
      if (auto p = std::dynamic_pointer_cast<rime::Phrase>(g)) {
        if (p->weight() < min_weight) min_weight = p->weight();
      }
    }

    const std::string preedit = top_phrase->preedit();
    for (int i = 0; i < n_hyps; ++i) {
      if (hyps[i].text[0] == '\0') continue;
      std::string txt(hyps[i].text);
      if (CountUtf8Codepoints(txt) != char_len) continue;
      if (!existing.insert(txt).second) continue;

      auto entry = rime::New<rime::DictEntry>();
      entry->text = std::move(txt);
      entry->code = code;
      entry->preedit = preedit;
      entry->weight = min_weight + tier3_prior_offset_;
      auto cand = rime::New<rime::Phrase>(top_phrase->language(), "songyan_lm_tier3", span_start,
                                          span_end, entry);
      indices.push_back(pool.size());
      pool.push_back(std::move(cand));
    }
  }

  rime::connection commit_conn_;
  rime::connection prop_conn_;
  std::unique_ptr<rime::Dictionary> dict_;
  bool dict_attempted_ = false;
  std::unordered_map<rime::SyllableId, std::string> sid_chars_cache_;
  std::string last_tier3_input_;
  bool schema_tier3_enabled_ = false;
  bool schema_tier3_on_demand_ = false;
  int tier3_beam_width_ = 4;
  int tier3_top_k_ = 4;
  int tier3_min_syllables_ = 4;
  int tier3_max_syllables_ = 32;
  double tier3_prior_offset_ = 0.0;
  double tier3_sync_margin_ = 2.5;
  double tier3_sync_min_avg_lm_ = -3.2;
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
      commit_conn_ = ctx->commit_notifier().connect([this](rime::Context* c) {
        OnCommitFromNotifier(c);
        pending_predict_ = true;
      });
      select_conn_ = ctx->select_notifier().connect([this](rime::Context*) {
        last_action_ = kSelect;
      });
      update_conn_ = ctx->update_notifier().connect([this](rime::Context* c) {
        OnContextUpdate(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop, /*allow_tier3_refresh=*/false);
          });
    }
  }

  ~SongyanLmPredictor() override {
    commit_conn_.disconnect();
    select_conn_.disconnect();
    update_conn_.disconnect();
    prop_conn_.disconnect();
  }

  rime::ProcessResult ProcessKeyEvent(const rime::KeyEvent& key_event) override {
    if (!engine_) return rime::kNoop;
    const int keycode = key_event.keycode();
    if (keycode == XK_BackSpace || keycode == XK_Escape) {
      last_action_ = kDelete;
      pending_predict_ = false;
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
    if (self_updating_ || !pending_predict_ || !ctx || !st.session ||
        !st.enabled.load(std::memory_order_acquire) ||
        !st.prediction_enabled.load(std::memory_order_acquire) ||
        !schema_prediction_enabled_ ||
        !ctx->composition().empty() ||
        ctx->get_option("ascii_mode") ||
        last_action_ == kDelete) {
      return;
    }
    pending_predict_ = false;
    st.last_commit_record = nullptr;
    if (ctx->commit_history().empty()) {
      return;
    }
    const auto& last_commit = ctx->commit_history().back();
    if (last_commit.text.empty() || last_commit.type == "punct" ||
        last_commit.type == "raw" || last_commit.type == "thru") {
      st.last_predictions.clear();
      return;
    }

    sylm_prediction_t raw[kPredictMaxCandidates];
    int n = sylm_predict_next(st.session, kPredictBeamWidth, kPredictMaxSteps,
                              kPredictMaxCandidates, raw);
    st.last_predictions.clear();
    if (n <= 0) return;
    st.last_predictions.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (raw[i].text[0] == '\0') continue;
      const unsigned char* p = reinterpret_cast<const unsigned char*>(raw[i].text);
      size_t len = std::strlen(raw[i].text);
      bool valid_utf8 = true;
      for (size_t j = 0; j < len;) {
        unsigned char b0 = p[j];
        if (b0 < 0x80) {
          if (b0 < 0x20 || b0 == 0x7F) { valid_utf8 = false; break; }
          j += 1;
        } else if ((b0 & 0xE0) == 0xC0) {
          if (j + 2 > len || (p[j + 1] & 0xC0) != 0x80) { valid_utf8 = false; break; }
          j += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
          if (j + 3 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80) {
            valid_utf8 = false;
            break;
          }
          if (b0 == 0xEF && p[j + 1] == 0xBF && p[j + 2] == 0xBD) { valid_utf8 = false; break; }
          j += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
          if (j + 4 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80 ||
              (p[j + 3] & 0xC0) != 0x80) {
            valid_utf8 = false;
            break;
          }
          j += 4;
        } else {
          valid_utf8 = false;
          break;
        }
      }
      if (valid_utf8) {
        st.last_predictions.emplace_back(raw[i].text, len);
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

  rime::connection commit_conn_;
  rime::connection select_conn_;
  rime::connection update_conn_;
  rime::connection prop_conn_;
  Action last_action_ = kUnspecified;
  bool pending_predict_ = false;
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

// Default per-edge penalty baked into sygr_query() (must stay aligned with sygr_engine.cc).
constexpr double kDefaultSygrEdgePenalty = -4.0;

// Unified Grammar dispatcher enforcing strict mutual exclusion between Songyan Grammar (.sygr)
// and librime-octagram (.gram):
//   - If `songyan_grammar/model` is configured (or `grammar/language` ends with `.sygr`), runs
//     sygr_query() exclusively and NEVER instantiates octagram.
//   - Otherwise, if a standard `.gram` language is configured and octagram is registered,
//     delegates exclusively to octagram and skips .sygr.
//   - Optional `songyan_grammar/edge_penalty` (double in [-30, 0]) overrides the per-edge
//     constant beta for .sygr only (has no effect when no grammar model is loaded).
//   - Optional `songyan_grammar/no_model_edge_penalty` (double in [-30, 0]) overrides the
//     per-edge constant beta when no grammar model is loaded; if unset, falls back to
//     librime::Grammar::Evaluate's neutral penalty (-13.815510557964274).
class SongyanGrammarComponent : public rime::Grammar {
 public:
  explicit SongyanGrammarComponent(rime::Config* config) {
    auto& st = state();
    std::string sygr_model;
    std::string octagram_lang;
    if (config) {
      double ep = 0.0;
      if (config->GetDouble("songyan_grammar/edge_penalty", &ep) &&
          std::isfinite(ep) && ep <= 0.0 && ep >= -30.0) {
        has_edge_penalty_ = true;
        edge_penalty_ = ep;
      }
      double nm_ep = 0.0;
      if (config->GetDouble("songyan_grammar/no_model_edge_penalty", &nm_ep) &&
          std::isfinite(nm_ep) && nm_ep <= 0.0 && nm_ep >= -30.0) {
        has_no_model_edge_penalty_ = true;
        no_model_edge_penalty_ = nm_ep;
      }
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

    // Neither songyan_grammar/model nor grammar/language is configured: leave grammar off
    // even if another input method left a .sygr model loaded in process state.
    use_sygr_ = false;
  }

  double Query(const std::string& context, const std::string& word, bool is_rear) override {
    if (octagram_delegate_) {
      return octagram_delegate_->Query(context, word, is_rear);
    }
    auto& st = state();
    if (use_sygr_ && st.grammar) {
      double base = sygr_query(st.grammar, context.c_str(), word.c_str(), is_rear ? 1 : 0);
      return has_edge_penalty_ ? (base - kDefaultSygrEdgePenalty + edge_penalty_) : base;
    }
    // When no grammar model is active, honor only an explicit no_model_edge_penalty;
    // otherwise match librime::Grammar::Evaluate's neutral penalty (-13.815510557964274).
    return has_no_model_edge_penalty_ ? no_model_edge_penalty_ : -13.815510557964274;
  }

 private:
  std::unique_ptr<rime::Grammar> octagram_delegate_;
  bool use_sygr_ = false;
  bool has_edge_penalty_ = false;
  double edge_penalty_ = kDefaultSygrEdgePenalty;
  bool has_no_model_edge_penalty_ = false;
  double no_model_edge_penalty_ = -13.815510557964274;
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
  st.last_commit_record = nullptr;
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
    state().tier3_trigger_armed.store(false, std::memory_order_release);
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

SYLM_API void sylm_rime_set_tier3_enabled(int enabled) {
  int mode = (enabled < 0) ? -1 : (enabled != 0 ? 1 : 0);
  state().tier3_mode.store(mode, std::memory_order_release);
  if (mode == 0) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
  }
}

SYLM_API void sylm_rime_set_tier3_on_demand(int on_demand) {
  int mode = (on_demand < 0) ? -1 : (on_demand != 0 ? 1 : 0);
  state().tier3_on_demand_mode.store(mode, std::memory_order_release);
  state().tier3_trigger_armed.store(false, std::memory_order_release);
}

SYLM_API void sylm_rime_trigger_tier3_once(void) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire) ||
      st.pending_keys.load(std::memory_order_acquire) > 0) {
    return;
  }
  st.tier3_trigger_armed.store(true, std::memory_order_release);
}

SYLM_API void sylm_rime_set_pending_keys(int pending_keys) {
  state().pending_keys.store(pending_keys, std::memory_order_release);
  if (pending_keys > 0) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
  }
}

SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  st.context_utf8.assign(utf8_before_cursor ? utf8_before_cursor : "", byte_len);
  TrimUtf8Prefix(st.context_utf8, kMaxContextBytes);
  st.last_commit_record = nullptr;
  return sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

SYLM_API void sylm_rime_trim_memory(void) {
  state().last_predictions.clear();
  state().context_utf8.clear();
  state().last_commit_record = nullptr;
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
