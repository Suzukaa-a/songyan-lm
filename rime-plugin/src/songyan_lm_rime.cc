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
#include "songyan_lm_typo.h"
#include "../songyan_ime/songyan_ime_spelling.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <tuple>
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
// Context window hysteresis: let context grow to ~120 CJK chars (360B) before trimming back
// to ~64 CJK chars (192B), preventing full KV-cache thrashing on every commit in long chats.
constexpr size_t kMaxContextBytes = 360;
constexpr size_t kTrimContextBytes = 192;
// Only neurally rerank secondary shorter-span groups if they have >=2 chars and start within
// the top visible candidate positions; trailing single-char fallbacks stay in Rime+.sygr order.
constexpr size_t kMaxSecondaryRerankStartRank = 6;
// Gentle prior preserving Rime/UserDictionary top-rank preference when LM scores are tied.
constexpr float kRimeRankPriorWeight = 0.15f;
// Downweight Rime's cumulative multi-segment Sentence weight relative to SongyanLM so
// max_sentences alternatives can be promoted without double-counting edge/grammar penalties.
constexpr float kSentenceRimePriorWeight = 0.25f;
// Empirically calibrated (eval_synergy.py across 18M/30M .sylm x 2M/6M .sygr): when .sygr is
// active with non-empty host context, scaling phrase relative weight to 0.30 avoids double-counting
// .sygr while preserving .sygr's +2.36% slang/entity precision edge.
constexpr float kPhraseWithGrammarPriorWeight = 0.30f;
// Clamp relative Rime/grammar weight drop so an OOV cliff cannot override neural LM semantics.
constexpr float kMinRelativeRimeWeight = -10.0f;
// Gentle protection for UserDictionary-learned phrases (custom names / workplace jargon) so a
// compact 18M/30M model does not demote explicitly learned user vocabulary.
constexpr float kUserPhraseProtectionBonus = 1.0f;
// Stronger protection for dynamically updated hotword dictionary entries (e.g. brand-new internet
// slang pushed via songyan-pinyin without retraining .sylm).
constexpr float kHotwordProtectionBonus = 3.0f;
// Temporary penalty when the user commits a candidate and immediately backspaces it away.
constexpr float kRejectedCandidatePenalty = 4.0f;
// In-memory session recency personalization cap (never persisted; wiped on privacy disable).
constexpr size_t kMaxSessionPhraseEntries = 128;
constexpr float kSessionRecencyStepBonus = 0.5f;
constexpr float kSessionRecencyMaxBonus = 1.5f;
// Natural-log weight gap separating exact matches from heavily penalized typo corrections
// (librime kCorrectionCredibility = log(0.01) ≈ -4.605). Applied to non-sentence phrases only.
constexpr double kCorrectionWeightGap = 3.5;
// Backspace presses (or input shrinks) closer together than this count as a held/rapid delete.
constexpr int64_t kRapidBackspaceWindowMs = 150;
// Default per-edge penalty baked into sygr_query() (must stay aligned with sygr_engine.cc).
constexpr double kDefaultSygrEdgePenalty = -4.0;

// Surgical Tier-3 calibration (per-character conditional logP from sylm_score_token_profile).
// Neighbour-key characters are admitted only on a spike at least this sharp; kept separate from
// tier3_patch_spike_thresh_ (which gates homophone patching) so a schema may loosen one alone.
constexpr float kNeighborPatchSpikeLogp = -7.5f;
// Both characters around the spike this surprising widen the window to 3 characters.
constexpr float kWideWindowNeighborLogp = -4.5f;
// Neighbour-key characters pay this much logP per squared key pitch of noisy-channel cost.
constexpr float kNeighborPenaltyPerCost = 2.6f;
// Window .sygr per-character logP (edge penalty excluded) above which the original window counts
// as a known word, and at/below which a homophone replacement counts as OOV.
constexpr double kSygrKnownWindowPerCharLogp = -3.0;
constexpr double kSygrOovWindowPerCharLogp = -4.5;
// Extra margin a patch must clear when it would replace a known .sygr window.
constexpr float kSygrGuardExtraMargin = 1.5f;
// Lattice / pure-initial supplements outrank Rime top-1 only when beating it by these logP gaps.
constexpr float kLatticePromoteMargin = 3.2f;
constexpr float kInitialPromoteMargin = 5.0f;
// Sentence lengths (characters) for which the K-best lattice supplement runs.
constexpr size_t kLatticeMinChars = 4;
constexpr size_t kLatticeMaxChars = 24;
// Minimum candidate length for legacy whole-sentence Tier-3 (`tier3_surgical: false`).
constexpr int kLegacyTier3MinChars = 4;

// In-filter Table+.sygr Viterbi: dictionary log-weight scale and per-segment penalties that
// favour multi-character words over single-character chains.
constexpr double kViterbiDictWeightScale = 0.35;
constexpr double kViterbiSingleCharSegmentPenalty = -2.8;
constexpr double kViterbiWordSegmentPenalty = -0.6;
// Per-segment baseline when no .sygr grammar is loaded (matches songyan_app_settings.yaml's
// no_model_edge_penalty), keeping Viterbi scores negative so per-character normalization
// compares repairs of different lengths fairly without a neural model.
constexpr double kViterbiNoGrammarSegmentPenalty = -5.0;
// 4+-syllable phrases share one weight-sorted tail bucket per 3-syllable prefix; entries past this
// rank are lighter than every scanned one; on the typo benchmark no match ranked past 106.
constexpr size_t kViterbiLongPhraseMaxScan = 128;
// Broken-input repair ranking: LM logP minus this weight times the key-edit cost, per character.
constexpr float kRepairEditCostLmWeight = 1.2f;
// Surgical windows span at most this many characters (sylm_patch_span accepts up to 6).
constexpr size_t kMaxSurgicalWindow = 4;
// Allow-list caps per syllable: Table::QueryWords is weight-sorted, so these keep the common
// characters of the typed syllable and of each neighbour-key syllable.
constexpr size_t kMaxSurgicalExactChars = 48;
constexpr size_t kMaxSurgicalNeighborChars = 24;
// Pure-initial expansion: characters taken per syllable, and kept per initial letter.
constexpr size_t kMaxCharsPerSyllableInitial = 24;
constexpr size_t kMaxCharsPerInitial = 80;

// .sygr per-character logP of a standalone window, excluding the per-edge base penalty so
// windows of different widths share thresholds.
double SygrWindowPerCharLogp(const SygrModel* grammar, const std::string& window, size_t chars) {
  return (sygr_query(grammar, "", window.c_str(), 0) - kDefaultSygrEdgePenalty) /
         static_cast<double>(std::max<size_t>(1, chars));
}

using songyan_lm::CanonicalSyllableToDoublePinyin;
using songyan_lm::CanonicalSyllableToDoublePinyinAlt;
using songyan_lm::CountUtf8Codepoints;
using songyan_lm::GetQwertyNeighbors;
using songyan_lm::InputParseKind;
using songyan_lm::IsDoublePinyinLayout;
using songyan_lm::Layout;
using songyan_lm::TouchAdjustedNeighborDist;
using songyan_lm::TouchSample;
using songyan_lm::TrailingAinTransposition;
using songyan_lm::Utf8CodepointOffsets;

struct GlobalLmState {
  sylm_model_t* model = nullptr;
  sylm_session_t* session = nullptr;
  SygrModel* grammar = nullptr;
  sylm_load_status_t last_model_status = SYLM_LOAD_OK;
  sylm_load_status_t last_grammar_status = SYLM_LOAD_OK;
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
  std::atomic<bool> last_key_was_backspace{false};
  std::atomic<bool> rapid_backspace_skipped{false};
  std::chrono::steady_clock::time_point last_backspace_time{};
  uint32_t consecutive_backspaces = 0;
  // Backspace-aware session suppression: tracks the most recent commit so immediately deleting it
  // suppresses that rejected candidate on the next retype.
  std::string last_committed_text;
  size_t last_committed_chars = 0;
  std::chrono::steady_clock::time_point last_commit_time{};
  size_t deleted_committed_chars = 0;
  std::string suppressed_candidate;
  std::chrono::steady_clock::time_point suppressed_until{};
  // In-memory session recency map (2-6 char phrases); never persisted, cleared on privacy disable.
  std::unordered_map<std::string, uint16_t> session_phrase_counts;
  // Per-composition touch offsets sent via the `songyan_lm.touch` property, keyed by the input
  // position of the key they produced; positions without a sample use static key distances.
  std::vector<TouchSample> touch_trace;
  // Deduplicates `songyan_lm.touch` across SongyanLmFilter and SongyanLmPredictor listeners.
  std::string last_touch_prop_val;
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

bool ContainsAsciiToken(const std::string& haystack, const char* token) {
  const size_t tlen = std::strlen(token);
  if (tlen == 0 || haystack.size() < tlen) return false;
  size_t pos = 0;
  while ((pos = haystack.find(token, pos)) != std::string::npos) {
    const bool left_ok =
        (pos == 0) || !std::isalnum(static_cast<unsigned char>(haystack[pos - 1]));
    const bool right_ok =
        (pos + tlen == haystack.size()) ||
        !std::isalnum(static_cast<unsigned char>(haystack[pos + tlen]));
    if (left_ok && right_ok) return true;
    pos += 1;
  }
  return false;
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
  } else if (prop == "songyan_lm.touch") {
    auto& st = state();
    const std::string val = ctx->get_property(prop);
    if (val.empty()) {
      st.touch_trace.clear();
      st.last_touch_prop_val.clear();
      return;
    }
    if (!st.enabled.load(std::memory_order_acquire)) {
      st.touch_trace.clear();
      return;
    }
    // Both SongyanLmFilter and SongyanLmPredictor subscribe to property_update_notifier; ignore
    // the duplicate dispatch for the exact same `<seq>:<ch>:<dx>,<dy>` value.
    if (val == st.last_touch_prop_val) return;
    st.last_touch_prop_val = val;

    // The host sets this immediately before feeding the key, so the key lands at the caret.
    TouchSample sample{};
    sample.pos = static_cast<uint32_t>(std::min(ctx->caret_pos(), ctx->input().size()));
    if (!songyan_lm::ParseTouchProperty(val, sample.seq, sample.ch, sample.dx, sample.dy)) {
      songyan_lm::TrimTouchTrace(st.touch_trace, sample.pos);
      return;
    }
    songyan_lm::RecordTouchSample(st.touch_trace, sample);
  } else if (prop == "songyan_lm.tier3_trigger") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || !ParseBoolProperty(val, true)) {
      state().tier3_trigger_armed.store(false, std::memory_order_release);
    } else if (allow_tier3_refresh) {
      // Accept any truthy or monotonically increasing nonce token (e.g. "1", "2", ...),
      // clear any stale backspace suppression from rapid deletion, arm one-shot Tier-3,
      // and ask librime to rebuild the non-confirmed menu synchronously.
      auto& st = state();
      st.last_key_was_backspace.store(false, std::memory_order_release);
      st.consecutive_backspaces = 0;
      const bool was_skipped =
          st.rapid_backspace_skipped.exchange(false, std::memory_order_acq_rel);
      sylm_rime_trigger_tier3_once();
      if ((st.tier3_trigger_armed.load(std::memory_order_acquire) || was_skipped) &&
          ctx->IsComposing()) {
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

void ResetBackspaceStreak(GlobalLmState& st) {
  st.last_key_was_backspace.store(false, std::memory_order_release);
  st.rapid_backspace_skipped.store(false, std::memory_order_release);
  st.consecutive_backspaces = 0;
}

void ClearSessionPersonalization(GlobalLmState& st) {
  st.last_committed_text.clear();
  st.last_committed_chars = 0;
  st.deleted_committed_chars = 0;
  st.suppressed_candidate.clear();
  st.suppressed_until = {};
  st.session_phrase_counts.clear();
  st.touch_trace.clear();
  st.last_touch_prop_val.clear();
}

// Appends a newly committed record from librime's commit_notifier() exactly once per commit.
// Never called speculatively during typing, so stale commits from an earlier input box cannot
// leak after the host frontend pushes empty cursor context via sylm_rime_set_context("").
void OnCommitFromNotifier(rime::Context* ctx) {
  if (!ctx) return;
  auto& st = state();
  ResetBackspaceStreak(st);
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return;
  const auto& history = ctx->commit_history();
  if (history.empty()) return;
  const auto& last = history.back();
  const void* rec_ptr = static_cast<const void*>(&last);
  if (rec_ptr == st.last_commit_record) {
    return;
  }
  st.last_commit_record = rec_ptr;
  st.touch_trace.clear();
  if (last.text.empty() || last.type == "raw" || last.type == "thru") {
    return;
  }
  const size_t committed_chars = CountUtf8Codepoints(last.text);
  st.last_committed_text = last.text;
  st.last_committed_chars = committed_chars;
  st.last_commit_time = std::chrono::steady_clock::now();
  st.deleted_committed_chars = 0;
  if (!st.suppressed_candidate.empty() && last.text != st.suppressed_candidate) {
    st.suppressed_candidate.clear();
    st.suppressed_until = {};
  }
  if (last.type != "punct" && committed_chars >= 2 && committed_chars <= 6) {
    auto it = st.session_phrase_counts.find(last.text);
    if (it != st.session_phrase_counts.end()) {
      if (it->second < 1000) ++it->second;
    } else if (st.session_phrase_counts.size() < kMaxSessionPhraseEntries) {
      st.session_phrase_counts.emplace(last.text, 1);
    }
  }
  st.context_utf8.append(last.text);
  if (st.context_utf8.size() > kMaxContextBytes) {
    TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
  }
  sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

bool IsAuxCandidateType(const std::string& type) {
  return type == "completion" || type == "raw" || type == "punct" ||
         type == "echo" || type == "prediction";
}

bool IsFullMixedPhrase(const rime::an<rime::Candidate>& candidate, size_t input_len) {
  return candidate && candidate->type() == "songyan_csw" &&
         candidate->start() == 0 && candidate->end() == input_len;
}

bool IsAsciiEnglishWord(const std::string& s) {
  if (s.empty()) return false;
  bool has_alpha = false;
  for (unsigned char c : s) {
    if (c >= 0x80) return false;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) has_alpha = true;
  }
  return has_alpha;
}

// Returns true when an exact full-span English dictionary match (table_translator@songyan_en)
// is already present near the top of the candidate pool, so broken-pinyin typo repair does not
// hijack valid English words like "apple", "chrome", "code", "token", or "hello" into Chinese.
bool HasTopExactEnglishMatch(const std::vector<rime::an<rime::Candidate>>& pool, size_t input_len) {
  const size_t check_n = std::min<size_t>(pool.size(), 4);
  for (size_t i = 0; i < check_n; ++i) {
    const auto& c = pool[i];
    if (!c || c->start() != 0 || c->end() != input_len) continue;
    auto genuine = rime::Candidate::GetGenuineCandidate(c);
    const std::string& ctype = genuine ? genuine->type() : c->type();
    if (ctype == "table" && IsAsciiEnglishWord(c->text())) {
      return true;
    }
  }
  return false;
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
    return;
  }
  state().last_model_status = SYLM_LOAD_UNREADABLE;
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

// Full pinyin on a numeric keypad uses the native mixed-language decoder.
std::string CompactPinyinSource(rime::Schema* schema) {
  const auto& id = schema->schema_id();
  if (id.compare(0, 9, "keyboard_") != 0) return {};
  const auto suffix = id.substr(id.rfind('_'));
  if (suffix != "_14" && suffix != "_18" && suffix != "_9") return {};
  auto* cfg = schema->config();
  std::string adapter, source, dictionary;
  if (!cfg || !cfg->GetString("keyboard_adapter/adapter_schema", &adapter) || adapter != id ||
      !cfg->GetString("keyboard_adapter/source_schema", &source) ||
      !cfg->GetString("translator/dictionary", &dictionary) || dictionary != "songyan_pinyin") return {};
  const auto layout = songyan_lm::LayoutForSchema(source);
  if (layout == Layout::kOther || (suffix == "_9" && layout == Layout::kFullPinyin)) return {};
  return source;
}

// The generated compact schema keeps the original spelling algebra and appends
// one-letter derivations. Explicit letter swipes and reading locks are not
// ambiguous keystrokes and must never be corrected as taps.
std::unique_ptr<songyan::ime::SpellingIndex> CompactSpellings(
    rime::Schema* schema, const std::string& source) {
  const auto& id = schema->schema_id();
  const auto suffix = id.substr(id.rfind('_'));
  if (suffix == "_9") return {};
  auto* cfg = schema->config();
  bool enabled = true;
  if (cfg->GetBool("songyan_typo/enabled", &enabled) && !enabled) return {};
  auto route = songyan::ime::RouteSongyanSchema(source);

  auto rules = cfg->GetList("speller/algebra");
  if (!rules) return {};
  std::string fold = "abcdefghijklmnopqrstuvwxyz";
  for (size_t i = 0; i < rules->size(); ++i) {
    std::string rule;
    auto value = rules->GetValueAt(i);
    if (value && value->GetString(&rule) && rule.size() == 11 &&
        rule.compare(0, 7, "derive/") == 0 && rule[8] == '/' && rule[10] == '/' &&
        rule[7] >= 'a' && rule[7] <= 'z' && rule[9] >= 'a' && rule[9] <= 'z')
      fold[rule[7] - 'a'] = rule[9];
  }
  size_t keys = 0;
  for (char c = 'a'; c <= 'z'; ++c) keys += fold[c - 'a'] == c;
  if (keys != (suffix == "_14" ? 14u : 18u)) return {};
  const auto& deployer = rime::Service::instance().deployer();
  for (const auto& root : {deployer.user_data_dir, deployer.shared_data_dir}) {
    const auto path = std::filesystem::path(root) / "dicts" / "songyan_spelling.syki";
    auto index = std::make_unique<songyan::ime::SpellingIndex>();
    if (index->Open(path.c_str(), route.mode, route.dp_layout)) {
      index->Fold(fold);
      return index;
    }
  }
  return {};
}

class SongyanLmFilter : public rime::Filter {
 public:
  explicit SongyanLmFilter(const rime::Ticket& ticket) : rime::Filter(ticket) {
    MaybeAutoLoadFromSchema(ticket);
    // Members carry the calibrated defaults; schema keys only override them.
    if (ticket.schema && ticket.schema->config()) {
      auto* cfg = ticket.schema->config();
      auto read_bool = [cfg](const char* key, bool& member) {
        bool v = member;
        if (cfg->GetBool(key, &v)) member = v;
      };
      auto read_int = [cfg](const char* key, int lo, int hi, int& member) {
        int v = member;
        if (cfg->GetInt(key, &v)) member = std::clamp(v, lo, hi);
      };
      auto read_double = [cfg](const char* key, double lo, double hi, auto& member) {
        double v = static_cast<double>(member);
        if (cfg->GetDouble(key, &v) && std::isfinite(v)) {
          member = static_cast<std::decay_t<decltype(member)>>(std::clamp(v, lo, hi));
        }
      };
      read_bool("songyan_lm/tier3", schema_tier3_enabled_);
      read_bool("songyan_lm/tier3_on_demand", schema_tier3_on_demand_);
      read_bool("songyan_lm/tier3_surgical", tier3_surgical_);
      read_bool("songyan_lm/tier3_neighbor_patch", tier3_neighbor_patch_);
      read_bool("songyan_lm/typo_repair", typo_repair_enabled_);
      read_int("songyan_lm/tier3_beam_width", 1, 8, tier3_beam_width_);
      tier3_top_k_ = std::min(tier3_top_k_, tier3_beam_width_);
      read_int("songyan_lm/tier3_top_k", 1, tier3_beam_width_, tier3_top_k_);
      // Legacy whole-sentence regeneration is only worth its cost on longer sentences.
      if (!tier3_surgical_) tier3_min_chars_ = kLegacyTier3MinChars;
      // The YAML keys predate the rename; they bound candidate characters (one per syllable).
      read_int("songyan_lm/tier3_min_syllables", 2, 16, tier3_min_chars_);
      read_int("songyan_lm/tier3_max_syllables", 4, 48, tier3_max_chars_);
      read_double("songyan_lm/tier3_prior_offset", -10.0, 2.0, tier3_prior_offset_);
      read_double("songyan_lm/tier3_sync_margin", 0.0, 20.0, tier3_sync_margin_);
      read_double("songyan_lm/tier3_sync_min_avg_lm", -15.0, 0.0, tier3_sync_min_avg_lm_);
      read_double("songyan_lm/tier3_patch_spike_thresh", -15.0, -3.0, tier3_patch_spike_thresh_);
      read_double("songyan_lm/tier3_homophone_margin", 0.0, 10.0, tier3_homophone_margin_);
      read_double("songyan_lm/tier3_typo_margin", 0.5, 12.0, tier3_typo_margin_);
      read_double("songyan_lm/sygr_skip_margin", 0.0, 30.0, sygr_skip_margin_);
      // Same resolution as SongyanGrammarComponent: a process-wide .sygr left loaded by another
      // schema does not rank this schema's candidates.
      std::string sygr_model;
      std::string grammar_language;
      cfg->GetString("songyan_grammar/model", &sygr_model);
      cfg->GetString("grammar/language", &grammar_language);
      schema_uses_sygr_ =
          !sygr_model.empty() ||
          (grammar_language.size() > 5 &&
           grammar_language.compare(grammar_language.size() - 5, 5, ".sygr") == 0);
    }
    const auto compact_source = ticket.schema ? CompactPinyinSource(ticket.schema) : std::string{};
    if (ticket.schema) {
      schema_id_ = ticket.schema->schema_id();
      layout_ = songyan_lm::LayoutForSchema(schema_id_);
      if (typo_repair_enabled_ && !compact_source.empty())
        compact_ = CompactSpellings(ticket.schema, compact_source);
    }
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      // The same dictionary runs on older clients that cannot keep Chinese
      // corrections alongside mixed phrases. Rime clears '_' on schema changes.
      compact_csw_ = !compact_source.empty();
      if (compact_csw_) ctx->set_property("_songyan_compact_csw", "1");
      commit_conn_ = ctx->commit_notifier().connect([this](rime::Context* c) {
        prev_input_.clear();
        shrink_streak_ = 0;
        last_tier3_input_.clear();
        last_repair_input_.clear();
        last_repair_texts_.clear();
        last_repair_session_ = nullptr;
        last_repair_grammar_ = nullptr;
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

  // librime calls this immediately before Apply() for the same segment; remember its span so
  // whole-input repairs are only offered when the segment actually covers the whole input.
  bool AppliesToSegment(rime::Segment* segment) override {
    seg_start_ = segment ? segment->start : 0;
    seg_end_ = segment ? segment->end : 0;
    return true;
  }

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* /*candidates*/) override {
    auto& st = state();
    if (!translation || !st.enabled.load(std::memory_order_acquire) ||
        st.pending_keys.load(std::memory_order_acquire) > 0) {
      return translation;
    }
    const bool has_session = (st.session != nullptr);
    if (!has_session && (!typo_repair_enabled_ || (layout_ == Layout::kOther && !compact_))) {
      return translation;
    }
    st.last_commit_record = nullptr;

    const std::string cur_input =
        (engine_ && engine_->context()) ? engine_->context()->input() : std::string();
    if (!last_repair_input_.empty() && cur_input != last_repair_input_) {
      last_repair_input_.clear();
      last_repair_texts_.clear();
    }
    // Drop samples of deleted keys here too: a backspace sends no touch sample of its own.
    songyan_lm::TrimTouchTrace(st.touch_trace, cur_input.size());
    const bool input_shrank =
        !prev_input_.empty() && cur_input.size() < prev_input_.size() &&
        prev_input_.compare(0, cur_input.size(), cur_input) == 0;
    if (cur_input.size() > prev_input_.size()) {
      ResetBackspaceStreak(st);
      shrink_streak_ = 0;
    } else if (input_shrank) {
      const auto now = std::chrono::steady_clock::now();
      const bool rapid =
          shrink_streak_ > 0 &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - last_shrink_time_)
                  .count() <= kRapidBackspaceWindowMs;
      shrink_streak_ = rapid ? (shrink_streak_ + 1) : 1;
      last_shrink_time_ = now;
    } else {
      // Non-shrinking refresh (e.g. post-pause refresh after rapid backspace): clear shrink state.
      shrink_streak_ = 0;
    }
    prev_input_ = cur_input;
    const bool is_deleting =
        input_shrank || st.last_key_was_backspace.load(std::memory_order_acquire);
    // Only skip neural work during sustained held/rapid backspace (3+ deletes within
    // kRapidBackspaceWindowMs); 1-2 deliberate backspaces run full LM immediately, and a
    // post-pause refresh clears rapid_backspace_skipped to re-rank once the finger lifts.
    const bool rapid_deleting =
        is_deleting && (st.consecutive_backspaces >= 3 || shrink_streak_ >= 3);
    if (rapid_deleting) {
      st.rapid_backspace_skipped.store(true, std::memory_order_release);
      return translation;
    }
    st.rapid_backspace_skipped.store(false, std::memory_order_release);

    const InputParseKind parse_kind = cur_input.empty()
                                          ? InputParseKind::kOther
                                          : songyan_lm::ClassifyInputParse(cur_input, layout_);
    const bool can_broken_repair =
        typo_repair_enabled_ && !rapid_deleting && parse_kind == InputParseKind::kBroken &&
        cur_input.size() >= 3 && seg_start_ == 0 && seg_end_ == cur_input.size();
    std::string ain_repaired_keys;
    const bool can_ain_repair =
        typo_repair_enabled_ && !rapid_deleting && layout_ == Layout::kFullPinyin &&
        parse_kind == InputParseKind::kIncompleteTrailing && seg_start_ == 0 &&
        seg_end_ == cur_input.size() && TrailingAinTransposition(cur_input, ain_repaired_keys);
    const bool can_compact_repair =
        compact_ && !rapid_deleting && seg_start_ == 0 && seg_end_ == cur_input.size() &&
        compact_->AcceptsFoldedKeys(cur_input) && engine_->context()->caret_pos() == cur_input.size();
    // Without a loaded .sylm model, stay completely out of the way on clean/incomplete input.
    if (!has_session && !can_broken_repair && !can_ain_repair && !can_compact_repair) {
      return translation;
    }
    // Allow broken-input repair to rescue empty translations (e.g. first-syllable double-pinyin
    // typo like "iwdmqi" for "isdmqi" where Rime produces 0 candidates).
    if (translation->exhausted() && !can_broken_repair && !can_ain_repair && !can_compact_repair) {
      return translation;
    }

    // Pull top-K candidates while keeping original rime::an<Candidate> pointers intact.
    std::vector<rime::an<rime::Candidate>> pool;
    pool.reserve(kMaxRerankCandidates + 4);
    while (!translation->exhausted() && pool.size() < kMaxRerankCandidates) {
      auto cand = translation->Peek();
      if (cand) pool.push_back(cand);
      translation->Next();
    }

    rime::CandidateList broken_repairs;
    rime::CandidateList compact_suggestions;
    bool swaps_only = false;
    if (can_compact_repair && !HasTopExactEnglishMatch(pool, cur_input.size())) {
      const bool broken = compact_->HasBrokenFoldedSpelling(cur_input);
      RepairCompactInput(cur_input, pool, broken, broken_repairs, compact_suggestions, swaps_only);
    }
    // A valid alternate reading is never sufficient evidence to displace
    // the user's original choice, even if the grammar prefers a correction.
    auto finish = [&](rime::CandidateList& ranked) {
      if (!compact_suggestions.empty()) {
        size_t position = std::min<size_t>(swaps_only ? 3 : 2, ranked.size());
        if (swaps_only) {
          // A swapped pair often spells a different word. Keep complete
          // phrases ahead of the alternative and put it before prefixes.
          while (position < ranked.size()) {
            const auto& cand = ranked[position];
            const auto real = rime::Candidate::GetGenuineCandidate(cand);
            if (cand->start() != 0 || cand->end() != cur_input.size() ||
                !real || real->type() != "phrase") break;
            ++position;
          }
        }
        for (auto it = compact_suggestions.rbegin(); it != compact_suggestions.rend(); ++it) {
          if (std::none_of(ranked.begin(), ranked.end(),
                           [&](const auto& c) { return c->text() == (*it)->text(); }))
            ranked.insert(ranked.begin() + position, std::move(*it));
        }
      }
      return rime::New<RerankedTranslation>(std::move(ranked), translation);
    };

    // On folded layouts (9/14/18-key), `folded_en_filter` places up to 2 high-frequency exact
    // English matches right after the top 2 Chinese candidates. Hold them aside before Chinese
    // SpanGroup neural reranking so they spend zero LM compute and are not buried behind an
    // entire Chinese SpanGroup, then re-insert them after the top 2 reranked Chinese candidates.
    std::vector<rime::an<rime::Candidate>> preserved_folded_en;
    if (has_session && broken_repairs.empty() && layout_ == Layout::kOther && !cur_input.empty()) {
      const size_t scan_n = std::min<size_t>(pool.size(), 4);
      size_t keep_mask = 0;
      for (size_t i = 0; i < scan_n && preserved_folded_en.size() < 2; ++i) {
        const auto& c = pool[i];
        if (!c || c->start() != 0 || c->end() != cur_input.size()) continue;
        auto genuine = rime::Candidate::GetGenuineCandidate(c);
        const std::string& ctype = genuine ? genuine->type() : c->type();
        if (ctype == "table" && IsAsciiEnglishWord(c->text())) {
          preserved_folded_en.push_back(c);
          keep_mask |= (size_t{1} << i);
        }
      }
      if (keep_mask != 0) {
        std::vector<rime::an<rime::Candidate>> remaining;
        remaining.reserve(pool.size() - preserved_folded_en.size());
        for (size_t i = 0; i < pool.size(); ++i) {
          if (i < scan_n && (keep_mask & (size_t{1} << i))) continue;
          remaining.push_back(std::move(pool[i]));
        }
        pool = std::move(remaining);
      }
    }

    const bool tier3_active = IsTier3Active();
    if (!last_tier3_input_.empty() && cur_input != last_tier3_input_) {
      last_tier3_input_.clear();
    }
    const bool is_compact_incomplete =
        (layout_ == Layout::kOther) && !pool.empty() && !cur_input.empty() &&
        seg_start_ == 0 && seg_end_ == cur_input.size() &&
        (pool[0]->end() < cur_input.size() || pool[0]->type() == "completion");
    const bool is_incomplete_trailing =
        (parse_kind == InputParseKind::kIncompleteTrailing) || is_compact_incomplete;
    const bool tier3_on_demand = IsTier3OnDemand();
    bool tier3_ran = false;

    // 0. Hard-gated broken-input typo repair (triggers ONLY when raw ASCII input fails strict
    //    syllable/flypy parsing, e.g. broken neighbor key, double-tap, swap, or omission;
    //    skips backspace retraction, mid-syllable incomplete prefixes, intentional abbrevs,
    //    and inputs that already matched an exact full-span English word in songyan_en).
    if (can_broken_repair && !HasTopExactEnglishMatch(pool, cur_input.size())) {
      MaybeRepairBrokenInput(st.session, st.grammar, cur_input, seg_start_, seg_end_, pool,
                             broken_repairs);
    } else if (can_ain_repair && !HasTopExactEnglishMatch(pool, cur_input.size())) {
      MaybeRepairTrailingAin(st.session, st.grammar, cur_input, ain_repaired_keys, seg_start_,
                             seg_end_, pool, broken_repairs);
    } else if (has_session && typo_repair_enabled_ && !rapid_deleting &&
               layout_ == Layout::kFullPinyin &&
               parse_kind == InputParseKind::kCleanComplete && cur_input.size() >= 5 &&
               seg_start_ == 0 && seg_end_ == cur_input.size() && !pool.empty() &&
               !HasTopExactEnglishMatch(pool, cur_input.size())) {
      // `t` -> `y` before `ian`/`iao`/`ie` splits into two valid syllables (`yi` + `an`/`ao`/`e`),
      // bypassing broken-input repair and fixed-length surgical patching (e.g. `jinyian` -> `仅以按`
      // instead of `今天`). Gate strictly on sentence top-1 so valid phrases (`议案`) are untouched.
      auto top_genuine = rime::Candidate::GetGenuineCandidate(pool[0]);
      if (top_genuine && top_genuine->type() == "sentence" && HasYianGlideSlip(cur_input)) {
        MaybeRepairYianGlideSlip(st.session, st.grammar, cur_input, seg_start_, seg_end_, pool,
                                 broken_repairs);
      }
    }
    // When broken-input repair already produced top ranked repairs, keep Rime's broken
    // fallback pool below them in Rime+.sygr order without spending a second neural pass and
    // evicting cand_pool on low-value fallback candidates.
    if (!broken_repairs.empty()) {
      std::unordered_set<std::string> seen;
      std::vector<rime::an<rime::Candidate>> merged;
      merged.reserve(broken_repairs.size() + pool.size());
      for (auto& c : broken_repairs) {
        if (seen.insert(c->text()).second) merged.push_back(std::move(c));
      }
      for (auto& c : pool) {
        if (seen.insert(c->text()).second) merged.push_back(std::move(c));
      }
      return rime::New<RerankedTranslation>(std::move(merged), translation);
    }
    if (!has_session) {
      return finish(pool);
    }

    if (pool.empty() || (pool.size() == 1 && !tier3_active && st.grammar == nullptr)) {
      if (!preserved_folded_en.empty()) {
        size_t insert_pos = 0;
        while (insert_pos < pool.size() && insert_pos < 2 &&
               pool[insert_pos]->start() == 0 && pool[insert_pos]->end() == cur_input.size()) {
          ++insert_pos;
        }
        pool.insert(pool.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                    std::make_move_iterator(preserved_folded_en.begin()),
                    std::make_move_iterator(preserved_folded_en.end()));
      }
      return finish(pool);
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
    bool mixed_lead = false;
    for (size_t i = 0; i < pool.size(); ++i) {
      size_t s = pool[i]->start();
      size_t e = pool[i]->end();
      bool aux = IsAuxCandidateType(pool[i]->type());
      auto genuine = rime::Candidate::GetGenuineCandidate(pool[i]);
      if (i == 0 && compact_csw_) mixed_lead = IsFullMixedPhrase(genuine, cur_input.size());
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

    for (auto& g : groups) {
      if (g.is_aux) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      const bool is_primary_span =
          (!pool.empty() && g.start == pool[0]->start() && g.end == pool[0]->end());
      // Skip neural rerank on off-page shorter-span fallback groups, and on trailing 1-char
      // groups when this schema scores with .sygr: Rime + .sygr already rank those cleanly,
      // saving ~30-40% Tier-1 latency and cand_pool capacity for cross-keystroke KV reuse.
      // Without .sygr, 1-char fallbacks are in raw dictionary-frequency order (e.g. 窝 before 我
      // for "wo") and the LM must still order them.
      const bool sygr_ranks_single_chars = schema_uses_sygr_ && st.grammar != nullptr;
      if (!is_primary_span &&
          ((g.char_len < 2 && sygr_ranks_single_chars) || g.indices.empty() ||
           g.indices[0] >= kMaxSecondaryRerankStartRank)) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      // Score the Chinese alternatives, but don't expand fallback sentences
      // that would reinterpret the English span as Chinese syllables.
      const bool tier3_eligible =
          tier3_active && !tier3_ran && !rapid_deleting && !is_incomplete_trailing &&
          !(mixed_lead && g.is_sentence) && !g.indices.empty() &&
          (g.is_sentence || (tier3_surgical_ && is_primary_span)) &&
          g.char_len >= static_cast<size_t>(tier3_min_chars_) &&
          g.char_len <= static_cast<size_t>(tier3_max_chars_);

      // Sentences never split into correction tiers, so this also gates tier 0 below.
      const bool lattice_eligible =
          !mixed_lead && g.is_sentence && is_primary_span && !rapid_deleting && !is_incomplete_trailing &&
          st.grammar != nullptr && !g.indices.empty() && g.indices.size() <= 2 &&
          g.char_len >= kLatticeMinChars && g.char_len <= kLatticeMaxChars;

      if (g.indices.size() <= 1 && !tier3_eligible && !lattice_eligible) {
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

      bool is_pure_initials = false;
      if (schema_id_ == "songyan_pinyin" && is_primary_span && g.start == 0 &&
          g.end == cur_input.size() && g.char_len == cur_input.size() &&
          cur_input.size() >= 2 && cur_input.size() <= 8) {
        is_pure_initials = true;
        for (char ch : cur_input) {
          if (ch < 'a' || ch > 'z') {
            is_pure_initials = false;
            break;
          }
        }
      }

      for (int t = 0; t < 2; ++t) {
        const auto& tier_ranks = tiers[t];
        if (tier_ranks.empty()) continue;

        const bool can_tier3 = (t == 0 && tier3_eligible);
        const bool can_lattice = (t == 0 && lattice_eligible);
        if (tier_ranks.size() == 1 && !can_tier3 && !can_lattice && !is_pure_initials) {
          reranked.push_back(pool[g.indices[tier_ranks[0]]]);
          continue;
        }

        const auto now_tp = std::chrono::steady_clock::now();
        const bool suppression_active =
            (tier_ranks.size() >= 2) && !st.suppressed_candidate.empty() &&
            (now_tp < st.suppressed_until);
        bool has_ascii_in_tier = false;
        for (size_t rank : tier_ranks) {
          if (IsAsciiEnglishWord(pool[g.indices[rank]]->text())) {
            has_ascii_in_tier = true;
            break;
          }
        }

        // Empty-context pure-initial abbreviations (e.g. "mtzw", "dtz", "bhys"): Rime's
        // frequency dictionary beats unconditioned neural LM by +13.4%, so preserve Rime order
        // and save 100% of neural compute.
        if (t == 0 && is_pure_initials && st.context_utf8.empty() && !has_ascii_in_tier &&
            !suppression_active) {
          for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
          continue;
        }

        // High-confidence .sygr / Rime skip gate (empty context, non-ASCII phrases only):
        // when top-1 leads top-2 by >= sygr_skip_margin_ (default 10.0), skip the neural forward
        // pass with zero empirical accuracy loss (~16% compute/battery saved).
        if (t == 0 && !can_tier3 && !is_pure_initials && st.context_utf8.empty() &&
            !g.is_sentence && !has_ascii_in_tier && !suppression_active && has_phrase_weights &&
            st.grammar != nullptr && sygr_skip_margin_ > 0.0f && tier_ranks.size() >= 2) {
          double best_w = -1e18;
          double second_w = -1e18;
          for (size_t rank : tier_ranks) {
            double w = rime_weights[rank];
            if (w > best_w) {
              second_w = best_w;
              best_w = w;
            } else if (w > second_w) {
              second_w = w;
            }
          }
          if ((best_w - second_w) >= static_cast<double>(sygr_skip_margin_)) {
            for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
            continue;
          }
        }

        // 1. Score existing Rime candidates first (fast incremental cand_pool KV-cache).
        // While mid-syllable or on unrepaired broken fallback pools (e.g. an earlier typo plus
        // an unfinished trailing syllable), cap neural scoring to the top 6 visible candidates
        // so cand_pool is not thrashed mid-word.
        constexpr size_t kMaxPartialRerankCount = 6;
        const bool cap_rerank =
            is_incomplete_trailing || (parse_kind == InputParseKind::kBroken);
        const size_t score_n =
            cap_rerank ? std::min(tier_ranks.size(), kMaxPartialRerankCount)
                       : tier_ranks.size();
        std::vector<std::string> texts;
        std::vector<const char*> cstrs;
        texts.reserve(score_n);
        cstrs.reserve(score_n);
        for (size_t k = 0; k < score_n; ++k) {
          texts.push_back(pool[g.indices[tier_ranks[k]]]->text());
          cstrs.push_back(texts.back().c_str());
        }
        std::vector<float> lm_scores(score_n, -1e9f);
        if (sylm_score_candidates(st.session, cstrs.data(), cstrs.size(), lm_scores.data(),
                                  /*length_norm=*/0) != 0) {
          for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
          continue;
        }

        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(score_n + 4);
        const bool use_grammar_phrase_scale =
            !g.is_sentence && (st.grammar != nullptr) && !st.context_utf8.empty();
        float best_blended = -1e30f;
        float second_blended = -1e30f;
        float best_lm = -1e30f;
        size_t best_pool_idx = g.indices[tier_ranks[0]];
        for (size_t k = 0; k < score_n; ++k) {
          size_t rank = tier_ranks[k];
          size_t pool_idx = g.indices[rank];
          const auto& cand = pool[pool_idx];
          const std::string& ctext = cand->text();
          auto genuine = rime::Candidate::GetGenuineCandidate(cand);
          const std::string& ctype = genuine ? genuine->type() : cand->type();
          float w_prior = 0.0f;
          if (has_phrase_weights && !IsAsciiEnglishWord(ctext)) {
            float rel_w = std::max(kMinRelativeRimeWeight,
                                   static_cast<float>(rime_weights[rank] - top_weight));
            if (g.is_sentence) {
              w_prior = kSentenceRimePriorWeight * rel_w;
            } else if (use_grammar_phrase_scale) {
              w_prior = kPhraseWithGrammarPriorWeight * rel_w;
            } else {
              w_prior = rel_w;
            }
          }
          float user_bonus = (ctype == "user_phrase")
                                 ? kUserPhraseProtectionBonus
                                 : ((ctype == "hotword") ? kHotwordProtectionBonus : 0.0f);
          float recency_bonus = 0.0f;
          if (!st.session_phrase_counts.empty()) {
            auto rit = st.session_phrase_counts.find(ctext);
            if (rit != st.session_phrase_counts.end() && rit->second >= 2) {
              recency_bonus = std::min(
                  kSessionRecencyMaxBonus,
                  kSessionRecencyStepBonus * static_cast<float>(rit->second - 1));
            }
          }
          float reject_penalty =
              (suppression_active && ctext == st.suppressed_candidate)
                  ? kRejectedCandidatePenalty
                  : 0.0f;
          float blended = lm_scores[k] + w_prior + user_bonus + recency_bonus - reject_penalty -
                          kRimeRankPriorWeight * static_cast<float>(k);
          scored.push_back({blended, pool_idx});
          if (blended > best_blended) {
            second_blended = best_blended;
            best_blended = blended;
            best_lm = lm_scores[k];
            best_pool_idx = pool_idx;
          } else if (blended > second_blended) {
            second_blended = blended;
          }
        }

        // 1b. K-best sentence lattice supplement: Rime's Poet typically emits only 1 full-sentence
        //     path, capping N-best Oracle at ~61.5%. When Rime emits <= 2 full sentences, run
        //     in-filter Table+.sygr beam=6 Viterbi (~0.4 ms) to expose up to 5 alternative full
        //     paths and score them in one batched Trie-GEMM call before Tier-3 runs.
        if (can_lattice) {
          MaybeSupplementSentenceLattice(st.session, st.grammar, g.start, g.end, g.char_len,
                                         best_pool_idx, best_lm, best_blended, g.indices, pool,
                                         scored);
        }

        // 2. Decide whether to invoke Tier-3 supplemental generation (zero threads in filter):
        //    - surgical mode (default, 5-8x faster): reads 0.003 ms per-char surprise profile from
        //      cand_pool and patches ONLY the 2-3 char surprise window via `sylm_patch_span`
        //      (handling both hard homophones and high-confidence neighbor-key collisions).
        //    - legacy full-regen mode (`tier3_surgical: false`): full `<PY>..<HZ>` regeneration.
        if (can_tier3) {
          if (tier3_surgical_) {
            bool allow_run = true;
            if (tier3_on_demand) {
              bool armed = st.tier3_trigger_armed.exchange(false, std::memory_order_acq_rel);
              bool same_input_reuse = (!cur_input.empty() && cur_input == last_tier3_input_);
              allow_run = armed || same_input_reuse;
            }
            if (allow_run) {
              if (MaybeSurgicalPatchTier3(st.session, g.start, g.end, g.char_len, best_pool_idx,
                                          best_lm, best_blended, g.indices, pool, scored)) {
                tier3_ran = true;
                if (tier3_on_demand && !cur_input.empty()) {
                  last_tier3_input_ = cur_input;
                }
              }
            }
          } else {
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
        }

        // 2b. Context-conditioned pure-initial expansion (e.g. "周累死了只想" + "tzfd" -> "躺着发呆"):
        //     only triggers when host context is non-empty, input is 3-6 pure initials, and no
        //     exact English match is at top-1. Promotes above Top-1 only by a strict +5.0 margin;
        //     otherwise surfaces right behind Top-1 so Top-5 doubles with zero Top-1 hijacks.
        if (t == 0 && is_pure_initials && !st.context_utf8.empty() && !rapid_deleting &&
            tier3_active && !tier3_on_demand && !tier3_ran && g.char_len >= 3 && g.char_len <= 6 &&
            !HasTopExactEnglishMatch(pool, cur_input.size())) {
          MaybeExpandContextInitials(st.session, st.grammar, cur_input, g.start, g.end, best_lm,
                                     best_blended, g.indices, pool, scored);
        }

        std::stable_sort(scored.begin(), scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& item : scored) {
          reranked.push_back(pool[item.second]);
        }
        for (size_t k = score_n; k < tier_ranks.size(); ++k) {
          reranked.push_back(pool[g.indices[tier_ranks[k]]]);
        }
      }
    }

    if (!preserved_folded_en.empty()) {
      size_t insert_pos = 0;
      while (insert_pos < reranked.size() && insert_pos < 2 &&
             reranked[insert_pos]->start() == 0 &&
             reranked[insert_pos]->end() == cur_input.size()) {
        ++insert_pos;
      }
      reranked.insert(reranked.begin() + static_cast<std::ptrdiff_t>(insert_pos),
                      std::make_move_iterator(preserved_folded_en.begin()),
                      std::make_move_iterator(preserved_folded_en.end()));
    }

    return finish(reranked);
  }

 private:
  // The user's last tap can be a deliberate initial after a complete word.
  // Compare that dictionary continuation only with its own shorter repair.
  size_t CompactContinuationStem(const std::string& raw, const rime::CandidateList& pool,
                                 const std::vector<songyan::ime::SpellingMatch>& choices) {
    if (pool.empty() || pool.front()->end() != raw.size()) return choices.size();
    const auto& word = pool.front()->text();
    for (size_t i = 0; i < choices.size(); ++i) {
      const auto& c = choices[i];
      if (c.tail_offset || c.ids.size() < 2 || word.compare(0, c.text.size(), c.text) != 0 ||
          CountUtf8Codepoints(word) != c.ids.size() + 1) continue;
      // The recent-phrase map is bounded, even in a long editing session.
      const auto& st = state();
      if (st.last_committed_text == c.text || st.session_phrase_counts.count(c.text) ||
          !compact_->HasDistinctTrailingKey(raw))
        break;
      const auto phrase = std::dynamic_pointer_cast<rime::Phrase>(
          rime::Candidate::GetGenuineCandidate(pool.front()));
      if (phrase && phrase->type() == "phrase" &&
          phrase->spans().PreviousStop(raw.size()) + 1 == raw.size() &&
          std::none_of(pool.begin(), pool.end(), [&](const auto& p) {
            return p->type() == "user_phrase" && p->text() == c.text;
          })) return i;
      break;
    }
    return choices.size();
  }

  void RepairCompactInput(const std::string& raw,
                          rime::CandidateList& pool, bool broken,
                          rime::CandidateList& leading, rime::CandidateList& suggestions,
                          bool& swaps_only) {
    auto& st = state();
    struct Pending {
      const std::atomic<int>& keys;
      bool stale() const { return keys.load(std::memory_order_acquire) > 0; }
    } pending{st.pending_keys};
    // The scheme's script converters precede this filter. A new simplified
    // string here would bypass the selected Traditional Chinese conversion.
    auto* ctx = engine_->context();
    if (ctx->get_option("zht") || ctx->get_option("zh_tw") || ctx->get_option("zh_hk")) return;
    // A complete code-switched phrase can precede a valid Chinese
    // correction. Judge it against the original Chinese alternative.
    bool mixed = false;
    for (const auto& c : pool) {
      auto head = rime::Candidate::GetGenuineCandidate(c);
      if (IsFullMixedPhrase(head, raw.size())) {
        mixed = true;
        continue;
      }
      if (head && (head->type() == "user_phrase" || head->type() == "hotword")) return;
      if (head && !broken && head->type() != "sentence") {
        if (head->type() != "phrase" || !compact_->CanSwapPairs(raw)) return;
        swaps_only = true;
      }
      break;
    }
    const auto* gram = schema_uses_sygr_ ? st.grammar : nullptr;
    std::function<float(const std::string&)> grammar;
    if (gram && !swaps_only) grammar = [&](const std::string& text) {
      return float(sygr_query(gram, st.context_utf8.c_str(), text.c_str(), 0) + 4.0);
    };
    auto choices = compact_->Match(raw, pending, grammar, swaps_only);
    if (choices.empty() || choices[0].edit == 0) return;
    // A foreign name often breaks the Chinese spelling graph. A sentence
    // assembled from fragments is weaker evidence than a dictionary word.
    const bool prefer_repair =
        broken && (!mixed || std::any_of(choices.begin(), choices.end(),
                                         [](const auto& c) { return c.tail_offset == 0; }));
    auto& repairs = prefer_repair ? leading : suggestions;
    auto clipped = pool.end();
    std::string preferred_stem;
    if (prefer_repair && choices.size() > 1 && st.session && !pending.stale()) {
      if (choices.size() > 6) choices.resize(6);
      std::vector<const char*> texts;
      for (const auto& c : choices) texts.push_back(c.text.c_str());
      const auto stem = mixed ? choices.size() : CompactContinuationStem(raw, pool, choices);
      if (stem < choices.size()) texts.push_back(pool.front()->text().c_str());
      std::vector<float> scores(texts.size());
      if (sylm_score_candidates(st.session, texts.data(), texts.size(), scores.data(), 0) != 0) return;
      // Reuse the repair length prior and the margin for displacing the first choice.
      constexpr float kLengthPrior = 4.f;
      if (stem < choices.size() && scores.back() + kLengthPrior > scores[stem] + kLatticePromoteMargin)
        preferred_stem = choices[stem].text;
      // The first abbreviated prefix may also be a whole-word correction.
      // Reranking can move it below the two leading repairs. Keep its place
      // without stranding the last key or swallowing a new syllable.
      const auto prefix = std::find_if(pool.begin(), pool.end(), [&](const auto& entry) {
        return entry->end() < raw.size();
      });
      if (!mixed && prefix != pool.end() && (*prefix)->start() == 0 &&
          (*prefix)->end() + 1 == raw.size() &&
          ((*prefix)->type() == "phrase" || (*prefix)->type() == "user_phrase") &&
          std::any_of(choices.begin(), choices.begin() + 2, [&](const auto& c) {
            return c.text == (*prefix)->text() && c.edit == 1 && compact_->CompletesFoldedFinal(raw, c);
          }) && compact_->HasBrokenFoldedSpelling(std::string_view(raw).substr(0, (*prefix)->end())))
        clipped = prefix;
      // All repairs use one edit. Compare using the same length correction
      // and lexical prior as the native spelling reranker.
      for (size_t i = 0; i < choices.size(); ++i) {
        auto& c = choices[i];
        c.logp = scores[i] + kLengthPrior * float(c.ids.size()) + .3f * c.logp;
      }
      std::stable_sort(choices.begin(), choices.end(),
                       [](const auto& a, const auto& b) { return a.score() > b.score(); });
    }
    if (pending.stale()) return;
    if (clipped != pool.end()) {
      auto complete = rime::New<rime::ShadowCandidate>(*clipped, "songyan_lm_typo_repair");
      complete->set_end(raw.size());
      *clipped = std::move(complete);
    }
    for (const auto& c : choices) {
      if (c.edit != 1 || c.ids.size() < 2) continue;
      if (repairs.size() == 2) {
        // A prefix with the same text would otherwise leave a stray key
        // after selection. Keep one more confirmed whole-word correction.
        if (!prefer_repair || !mixed) break;
        if (c.tail_offset || std::none_of(pool.begin(), pool.end(), [&](const auto& entry) {
              return entry->start() == 0 && entry->end() < raw.size() && entry->text() == c.text;
            })) continue;
      }
      repairs.push_back(rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair", 0, raw.size(), c.text));
      if (repairs.size() == 3) break;
    }
    if (!preferred_stem.empty() && !leading.empty() && leading.front()->text() == preferred_stem) {
      if (leading.size() == 2 && leading[1]->text() == pool.front()->text())
        std::swap(leading[0], leading[1]);
      else
        leading.insert(leading.begin(), pool.front());
    }
  }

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
    // Table::QueryWords entries are sorted by descending weight; surgical Tier-3 only consumes
    // at most 48 exact / 24 neighbor characters, so capping at 96 avoids scanning hundreds of
    // rare CJK Extension entries on common syllables.
    constexpr size_t kMaxCachedCharsPerSyllable = 96;
    std::string chars;
    std::unordered_set<std::string> seen;
    seen.reserve(kMaxCachedCharsPerSyllable * 2);
    for (const auto& table : dict_->tables()) {
      if (!table || !table->IsOpen()) continue;
      rime::TableAccessor a = table->QueryWords(sid);
      while (!a.exhausted() && seen.size() < kMaxCachedCharsPerSyllable) {
        if (const auto* e = a.entry()) {
          std::string txt = table->GetEntryText(*e);
          if (CountUtf8Codepoints(txt) == 1 && seen.insert(txt).second) {
            chars.append(txt);
          }
        }
        a.Next();
      }
      if (seen.size() >= kMaxCachedCharsPerSyllable) break;
    }
    auto [ins_it, _] = sid_chars_cache_.emplace(sid, std::move(chars));
    return ins_it->second;
  }

  void EnsureSyllableReverseIndex() {
    if (syl_index_built_ || !dict_ || !dict_->primary_table()) return;
    syl_index_built_ = true;
    auto* tbl = dict_->primary_table().get();
    const bool need_dp = IsDoublePinyinLayout(layout_);
    // Table syllable IDs are dense [0 .. syllabary_size); query until empty.
    for (rime::SyllableId sid = 0; sid < 2048; ++sid) {
      std::string syl = tbl->GetSyllableById(sid);
      if (syl.empty()) {
        if (sid > 600) break;
        continue;
      }
      // Exclude non-standard 1-letter abbrev tokens (keep only valid vowels a/e/o).
      if (syl.size() == 1 && syl[0] != 'a' && syl[0] != 'e' && syl[0] != 'o') {
        continue;
      }
      syl_to_id_.emplace(syl, sid);
      if (const uint32_t packed = songyan_lm::PackKeys(syl)) {
        repair_lexicon_.full_syllables.insert(packed);
      }
      if (need_dp) {
        auto register_dp = [&](const std::string& code) {
          const uint32_t packed_dp = songyan_lm::PackKeys(code);
          if (code.size() != 2 || packed_dp == 0) return;
          flypy_to_sids_[code].push_back(sid);
          float& logfreq = repair_lexicon_.flypy_codes.emplace(packed_dp, -1.0f).first->second;
          // Estimate syllable log-frequency from top entry weight for omission repair ranking.
          rime::TableAccessor acc = tbl->QueryWords(sid);
          if (!acc.exhausted()) {
            if (const auto* e = acc.entry()) {
              const float lf =
                  static_cast<float>(std::max<double>(0.0, static_cast<double>(e->weight)));
              logfreq = std::max(logfreq, lf);
            }
          }
        };
        register_dp(CanonicalSyllableToDoublePinyin(syl, layout_));
        register_dp(CanonicalSyllableToDoublePinyinAlt(syl, layout_));
      }
    }
  }

  bool ParseFullPinyinToSids(const std::string& keys,
                             std::vector<std::vector<rime::SyllableId>>& out_groups) const {
    const size_t n = keys.size();
    constexpr size_t kMaxSyl = 6;
    constexpr int kInf = 1000000;
    std::vector<int> dp(n + 1, kInf);
    std::vector<int> prev(n + 1, -1);
    std::vector<rime::SyllableId> prev_sid(n + 1, 0);
    dp[0] = 0;
    for (size_t i = 0; i < n; ++i) {
      if (dp[i] >= kInf) continue;
      const size_t lim = std::min(kMaxSyl, n - i);
      for (size_t l = 1; l <= lim; ++l) {
        auto it = syl_to_id_.find(keys.substr(i, l));
        if (it != syl_to_id_.end() && dp[i] + 1 < dp[i + l]) {
          dp[i + l] = dp[i] + 1;
          prev[i + l] = static_cast<int>(i);
          prev_sid[i + l] = it->second;
        }
      }
    }
    if (dp[n] >= kInf) return false;
    out_groups.clear();
    for (int cur = static_cast<int>(n); cur > 0; cur = prev[cur]) {
      out_groups.push_back({prev_sid[cur]});
    }
    std::reverse(out_groups.begin(), out_groups.end());
    return !out_groups.empty();
  }

  bool ParseFlypyToSids(const std::string& keys,
                        std::vector<std::vector<rime::SyllableId>>& out_groups) const {
    const size_t n = keys.size();
    if (n == 0 || (n % 2) != 0) return false;
    out_groups.clear();
    out_groups.reserve(n / 2);
    for (size_t i = 0; i < n; i += 2) {
      auto it = flypy_to_sids_.find(keys.substr(i, 2));
      if (it == flypy_to_sids_.end() || it->second.empty()) return false;
      out_groups.push_back(it->second);
    }
    return !out_groups.empty();
  }

  // Fast phrase Viterbi decoder over dict_->tables() + .sygr (~0.25-0.45 ms, zero re-entrancy).
  // States keep a parent pointer and their last word rather than the sentence text; sentences
  // are materialised once at the end.
  void DecodeSyllableGroupsViterbi(const std::vector<std::vector<rime::SyllableId>>& groups,
                                   const SygrModel* grammar,
                                   std::vector<std::string>& out_sentences,
                                   size_t beam_width = 2,
                                   std::vector<double>* out_scores = nullptr) const {
    const size_t m = groups.size();
    if (m == 0 || m > 24 || !dict_) return;

    struct State {
      double score;
      uint64_t text_hash;  // FNV-1a of the sentence so far; equal texts are merged.
      uint32_t parent_pos;
      uint32_t parent_idx;
      uint32_t word;  // Index into `words`; also the .sygr left context of the next word.
    };
    constexpr uint32_t kRoot = UINT32_MAX;
    constexpr uint64_t kFnvOffset = 1469598103934665603ULL;
    constexpr uint64_t kFnvPrime = 1099511628211ULL;
    const size_t kBeam = std::clamp<size_t>(beam_width, 1, 8);
    std::vector<std::vector<State>> dp(m + 1);
    std::vector<std::string> words(1);
    dp[0].push_back({0.0, kFnvOffset, kRoot, kRoot, 0});

    std::vector<uint32_t> chain;
    auto materialize = [&](uint32_t pos, uint32_t idx, std::string& out) {
      chain.clear();
      while (pos != kRoot) {
        const State& st = dp[pos][idx];
        chain.push_back(st.word);
        pos = st.parent_pos;
        idx = st.parent_idx;
      }
      out.clear();
      for (auto it = chain.rbegin(); it != chain.rend(); ++it) out.append(words[*it]);
    };
    std::string text_a;
    std::string text_b;

    std::vector<std::pair<std::string, double>> cands;
    cands.reserve(16);
    std::vector<uint32_t> cand_words;

    for (size_t i = 0; i < m; ++i) {
      if (dp[i].empty()) continue;
      const size_t max_len = std::min<size_t>(4, m - i);
      for (size_t len = 1; len <= max_len; ++len) {
        cands.clear();
        // Expand syllable combinations for this length (typically 1..2 combos).
        std::vector<rime::Code> codes(1);
        for (size_t k = 0; k < len; ++k) {
          const auto& opts = groups[i + k];
          if (opts.size() == 1) {
            for (auto& c : codes) c.push_back(opts[0]);
          } else {
            std::vector<rime::Code> next_codes;
            next_codes.reserve(codes.size() * opts.size());
            for (const auto& c : codes) {
              for (rime::SyllableId sid : opts) {
                rime::Code nc = c;
                nc.push_back(sid);
                next_codes.push_back(std::move(nc));
                if (next_codes.size() >= 6) break;
              }
              if (next_codes.size() >= 6) break;
            }
            codes = std::move(next_codes);
          }
        }

        for (const auto& table : dict_->tables()) {
          if (!table || !table->IsOpen()) continue;
          for (const auto& code : codes) {
            rime::TableAccessor acc =
                (len == 1) ? table->QueryWords(code[0]) : table->QueryPhrases(code);
            size_t taken = 0;
            size_t scanned = 0;
            const size_t limit = (len == 1) ? 5 : 3;
            const size_t max_scan = (len > 3) ? kViterbiLongPhraseMaxScan : 48;
            while (!acc.exhausted() && taken < limit && scanned < max_scan) {
              ++scanned;
              // Table::QueryPhrases only indexes the first 3 syllables (Code::kIndexCodeMaxLength)
              // and returns the entire TailIndex bucket for len >= 4; verify extra_code exactly
              // before decoding text so 4-syllable lookups never match a different 4th syllable.
              if (len > 3) {
                const auto* ec = acc.extra_code();
                if (!ec || ec->size != len - 3) {
                  acc.Next();
                  continue;
                }
                bool match = true;
                for (size_t j = 0; j < len - 3; ++j) {
                  if (ec->at[j] != code[3 + j]) {
                    match = false;
                    break;
                  }
                }
                if (!match) {
                  acc.Next();
                  continue;
                }
              }
              if (const auto* e = acc.entry()) {
                std::string txt = table->GetEntryText(*e);
                if (!txt.empty() && CountUtf8Codepoints(txt) == len) {
                  auto it = std::find_if(cands.begin(), cands.end(),
                                         [&](const auto& c) { return c.first == txt; });
                  if (it == cands.end()) {
                    cands.emplace_back(std::move(txt), e->weight);
                  } else if (e->weight > it->second) {
                    it->second = e->weight;
                  }
                  ++taken;
                }
              }
              acc.Next();
            }
          }
        }
        if (cands.empty()) continue;
        std::stable_sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
          return a.second != b.second ? a.second > b.second : a.first < b.first;
        });
        if (cands.size() > 4) cands.resize(4);
        cand_words.clear();
        for (auto& c : cands) {
          cand_words.push_back(static_cast<uint32_t>(words.size()));
          words.push_back(c.first);
        }

        const int is_rear = (i + len == m) ? 1 : 0;
        const double seg_pen =
            (len == 1) ? kViterbiSingleCharSegmentPenalty : kViterbiWordSegmentPenalty;
        auto& bucket = dp[i + len];
        for (size_t pi = 0; pi < dp[i].size(); ++pi) {
          const State prev = dp[i][pi];
          for (size_t ci = 0; ci < cands.size(); ++ci) {
            const std::string& word = cands[ci].first;
            const double gram =
                grammar ? sygr_query(grammar, words[prev.word].c_str(), word.c_str(), is_rear)
                        : kViterbiNoGrammarSegmentPenalty;
            const double sc = prev.score + seg_pen + kViterbiDictWeightScale * cands[ci].second + gram;
            uint64_t h = prev.text_hash;
            for (unsigned char ch : word) h = (h ^ ch) * kFnvPrime;
            const State next{sc, h, static_cast<uint32_t>(i), static_cast<uint32_t>(pi),
                             cand_words[ci]};

            size_t pos = bucket.size();
            for (size_t k = 0; k < bucket.size(); ++k) {
              if (bucket[k].text_hash != h) continue;
              materialize(static_cast<uint32_t>(i + len), static_cast<uint32_t>(k), text_a);
              materialize(static_cast<uint32_t>(i), static_cast<uint32_t>(pi), text_b);
              text_b.append(word);
              if (text_a == text_b) {
                pos = k;
                break;
              }
            }
            if (pos < bucket.size()) {
              if (sc <= bucket[pos].score) continue;
              bucket[pos] = next;
            } else if (bucket.size() < kBeam || sc > bucket.back().score) {
              bucket.push_back(next);
            } else {
              continue;
            }
            // Keep the bucket sorted by score (ties keep arrival order) and within the beam.
            while (pos > 0 && bucket[pos - 1].score < bucket[pos].score) {
              std::swap(bucket[pos - 1], bucket[pos]);
              --pos;
            }
            if (bucket.size() > kBeam) bucket.resize(kBeam);
          }
        }
      }
    }

    for (size_t k = 0; k < dp[m].size(); ++k) {
      materialize(static_cast<uint32_t>(m), static_cast<uint32_t>(k), text_a);
      if (!text_a.empty()) {
        out_sentences.push_back(text_a);
        if (out_scores) out_scores->push_back(dp[m][k].score);
      }
    }
  }

  static bool HasYianGlideSlip(const std::string& input) {
    return input.find("yian") != std::string::npos || input.find("yiao") != std::string::npos ||
           input.find("yie") != std::string::npos;
  }

  // Repairs `t` -> `y` slips before `ian`/`iao`/`ie` that accidentally parse as `yi` + `an`/`ao`/`e`
  // (e.g. `jinyian` -> `今天`, `mingyian` -> `明天`, `yianqi` -> `天气`, `jinyianyianqi` -> `今天天气`).
  // Only promotes when neural per-char LM score beats Rime's sentence top-1 by a strict margin.
  void MaybeRepairYianGlideSlip(sylm_session_t* session, const SygrModel* grammar,
                                const std::string& cur_input, size_t span_start, size_t span_end,
                                const std::vector<rime::an<rime::Candidate>>& pool,
                                std::vector<rime::an<rime::Candidate>>& out_repairs) {
    if (pool.empty() || !EnsureDictionaryLoaded()) return;
    EnsureSyllableReverseIndex();

    struct SlipEdit {
      std::string keys;
      float cost;
    };
    std::vector<SlipEdit> edits;
    std::unordered_set<std::string> seen_keys;
    std::vector<size_t> positions;
    for (size_t i = 0; i + 3 <= cur_input.size(); ++i) {
      if (cur_input[i] != 'y' || cur_input[i + 1] != 'i') continue;
      const bool is_yian = (i + 4 <= cur_input.size() && cur_input.compare(i, 4, "yian") == 0);
      const bool is_yiao = (i + 4 <= cur_input.size() && cur_input.compare(i, 4, "yiao") == 0);
      const bool is_yie = (cur_input.compare(i, 3, "yie") == 0);
      if (is_yian || is_yiao || is_yie) {
        positions.push_back(i);
        std::string mut = cur_input;
        mut[i] = 't';
        if (seen_keys.insert(mut).second) edits.push_back({std::move(mut), 1.0f});
      }
    }
    if (positions.size() >= 2 && positions.size() <= 3) {
      std::string all_mut = cur_input;
      for (size_t pos : positions) all_mut[pos] = 't';
      if (seen_keys.insert(all_mut).second) {
        edits.push_back({std::move(all_mut), static_cast<float>(positions.size())});
      }
    }
    if (edits.empty()) return;

    std::unordered_map<std::string, float> cand_cost;
    std::vector<std::string> texts;
    texts.reserve(12);
    const std::string& orig_text = pool[0]->text();
    texts.push_back(orig_text);

    std::vector<std::vector<rime::SyllableId>> groups;
    std::vector<std::string> decoded;
    for (const auto& ed : edits) {
      if (!ParseFullPinyinToSids(ed.keys, groups)) continue;
      decoded.clear();
      DecodeSyllableGroupsViterbi(groups, grammar, decoded, /*beam_width=*/4);
      for (size_t di = 0; di < std::min<size_t>(decoded.size(), 3); ++di) {
        const std::string& s = decoded[di];
        if (s == orig_text) continue;
        auto it = cand_cost.find(s);
        if (it == cand_cost.end()) {
          cand_cost[s] = ed.cost;
          texts.push_back(s);
        } else if (ed.cost < it->second) {
          it->second = ed.cost;
        }
      }
    }
    if (texts.size() <= 1) return;

    std::vector<const char*> cstrs;
    cstrs.reserve(texts.size());
    for (const auto& s : texts) cstrs.push_back(s.c_str());
    std::vector<float> lm_scores(texts.size(), -1e9f);
    if (sylm_score_candidates(session, cstrs.data(), cstrs.size(), lm_scores.data(), 0) != 0) {
      return;
    }

    const size_t orig_clen = std::max<size_t>(1, CountUtf8Codepoints(orig_text));
    const float orig_avg = lm_scores[0] / static_cast<float>(orig_clen);
    constexpr float kYianPromotePerCharMargin = 0.25f;
    constexpr float kYianPromoteTotalMargin = 5.0f;

    std::vector<std::pair<float, size_t>> winners;
    for (size_t i = 1; i < texts.size(); ++i) {
      const size_t clen = std::max<size_t>(1, CountUtf8Codepoints(texts[i]));
      const float adj_total = lm_scores[i] - kRepairEditCostLmWeight * cand_cost[texts[i]];
      const float adj = adj_total / static_cast<float>(clen);
      if (adj - orig_avg >= kYianPromotePerCharMargin &&
          adj_total - lm_scores[0] >= kYianPromoteTotalMargin) {
        winners.push_back({adj, i});
      }
    }
    if (winners.empty()) return;
    std::sort(winners.begin(), winners.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    const size_t emit_n = std::min<size_t>(2, winners.size());
    for (size_t i = 0; i < emit_n; ++i) {
      out_repairs.push_back(rime::New<rime::SimpleCandidate>(
          "songyan_lm_typo_repair", span_start, span_end, texts[winners[i].second]));
    }
  }

  // Repairs trailing `[bpmdtnl]ain` -> `[bpmdtnl]ian` transpositions (e.g. `jintain` -> `今天`,
  // `fangbain` -> `方便`, `yidain` -> `一点`) that parse as `<C>ai` + trailing `n`. Works with or
  // without a loaded .sylm model. Because `cur_input` is already classified as kIncompleteTrailing
  // (ending in bare `n`) and exact English matches are filtered by the caller, any full-span
  // candidate in `pool` relies on a trailing 1-letter `n` abbreviation (e.g. `一袋奶` for `yidain`).
  void MaybeRepairTrailingAin(sylm_session_t* session, const SygrModel* grammar,
                              const std::string& cur_input, const std::string& repaired_keys,
                              size_t span_start, size_t span_end,
                              const std::vector<rime::an<rime::Candidate>>& pool,
                              std::vector<rime::an<rime::Candidate>>& out_repairs) {
    if (cur_input == last_repair_input_ && session == last_repair_session_ &&
        grammar == last_repair_grammar_) {
      for (const auto& txt : last_repair_texts_) {
        out_repairs.push_back(rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair",
                                                               span_start, span_end, txt));
      }
      return;
    }
    if (!EnsureDictionaryLoaded()) return;
    EnsureSyllableReverseIndex();

    std::vector<std::vector<rime::SyllableId>> groups;
    if (!ParseFullPinyinToSids(repaired_keys, groups)) return;
    std::vector<std::string> decoded;
    std::vector<double> decoded_scores;
    DecodeSyllableGroupsViterbi(groups, grammar, decoded, /*beam_width=*/6, &decoded_scores);
    if (decoded.empty()) return;

    std::vector<float> scores(decoded.size(), -1e9f);
    if (session) {
      std::vector<const char*> cstrs;
      cstrs.reserve(decoded.size());
      for (const auto& s : decoded) cstrs.push_back(s.c_str());
      if (sylm_score_candidates(session, cstrs.data(), cstrs.size(), scores.data(), 0) != 0) {
        return;
      }
    } else {
      for (size_t i = 0; i < decoded.size(); ++i) {
        scores[i] = (i < decoded_scores.size()) ? static_cast<float>(decoded_scores[i]) : -1e9f;
      }
    }

    std::vector<std::pair<float, size_t>> ranked;
    ranked.reserve(decoded.size());
    for (size_t i = 0; i < decoded.size(); ++i) {
      ranked.push_back({scores[i], i});
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const size_t emit_n = std::min<size_t>(3, ranked.size());
    last_repair_input_ = cur_input;
    last_repair_session_ = session;
    last_repair_grammar_ = grammar;
    last_repair_texts_.clear();
    for (size_t i = 0; i < emit_n; ++i) {
      const std::string& txt = decoded[ranked[i].second];
      if (!pool.empty() && pool[0]->text() == txt) continue;
      last_repair_texts_.push_back(txt);
      out_repairs.push_back(rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair",
                                                             span_start, span_end, txt));
    }
  }

  // Hard-gated broken-input typo repair (works for ALL tiers, including no-.sylm fallback via
  // Table+.sygr Viterbi scoring): triggers ONLY when raw ASCII input fails strict syllable/double-pinyin
  // parsing, generates localized 1-edit repairs, decodes via fast Table+.sygr Viterbi, and ranks
  // in ONE batched Tier-1 call when a .sylm session is loaded (or directly by Viterbi score
  // minus edit cost when no .sylm is loaded).
  // Repairs are plain SimpleCandidates so committing one never teaches the user dictionary that
  // the mistyped keys spell the corrected word.
  void MaybeRepairBrokenInput(sylm_session_t* session, const SygrModel* grammar,
                              const std::string& cur_input, size_t span_start, size_t span_end,
                              const std::vector<rime::an<rime::Candidate>>& pool,
                              std::vector<rime::an<rime::Candidate>>& out_repairs) {
    if (layout_ == Layout::kOther) return;
    const bool is_dp = IsDoublePinyinLayout(layout_);

    // Fast repeat-query cache (e.g., paging candidates)
    if (cur_input == last_repair_input_ && session == last_repair_session_ &&
        grammar == last_repair_grammar_) {
      for (const auto& txt : last_repair_texts_) {
        out_repairs.push_back(rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair",
                                                               span_start, span_end, txt));
      }
      return;
    }

    if (!EnsureDictionaryLoaded()) return;
    EnsureSyllableReverseIndex();
    const std::vector<songyan_lm::KeyRepair> ranked = songyan_lm::GenerateKeyRepairs(
        cur_input, layout_, repair_lexicon_, state().touch_trace);
    if (ranked.empty()) return;

    // Decode top-8 repaired keystrings via fast in-filter Table+.sygr beam=6 Viterbi: take the
    // best sentence from every ranked keystring first so earlier keystrings never crowd out later
    // omission insertions, then backfill runner-up beam hypotheses up to 16 unique sentences.
    std::unordered_map<std::string, float> cand_cost;
    std::unordered_map<std::string, float> cand_viterbi;
    std::unordered_map<std::string, rime::Code> cand_code;
    std::vector<std::string> ordered_texts;
    std::vector<std::tuple<std::string, float, float, rime::Code>> secondary_texts;
    ordered_texts.reserve(16);
    std::vector<std::vector<rime::SyllableId>> groups;
    std::vector<std::string> decoded;
    std::vector<double> decoded_scores;
    auto better_hypothesis = [&](float new_viterbi, float new_cost, float old_viterbi,
                                 float old_cost) {
      if (session) return new_cost < old_cost;
      return (new_viterbi - kRepairEditCostLmWeight * new_cost) >
             (old_viterbi - kRepairEditCostLmWeight * old_cost);
    };
    for (const auto& kr : ranked) {
      bool ok = is_dp ? ParseFlypyToSids(kr.keys, groups)
                      : ParseFullPinyinToSids(kr.keys, groups);
      if (!ok) continue;
      rime::Code primary_code;
      primary_code.reserve(groups.size());
      for (const auto& g : groups) {
        if (!g.empty()) primary_code.push_back(g[0]);
      }
      decoded.clear();
      decoded_scores.clear();
      DecodeSyllableGroupsViterbi(groups, grammar, decoded, /*beam_width=*/6, &decoded_scores);
      for (size_t di = 0; di < decoded.size(); ++di) {
        const std::string& s = decoded[di];
        const float vscore =
            (di < decoded_scores.size()) ? static_cast<float>(decoded_scores[di]) : -1e9f;
        if (di == 0) {
          auto it = cand_cost.find(s);
          if (it == cand_cost.end()) {
            cand_cost[s] = kr.cost;
            cand_viterbi[s] = vscore;
            cand_code[s] = primary_code;
            ordered_texts.push_back(s);
          } else if (better_hypothesis(vscore, kr.cost, cand_viterbi[s], it->second)) {
            it->second = kr.cost;
            cand_viterbi[s] = vscore;
            cand_code[s] = primary_code;
          }
        } else {
          secondary_texts.emplace_back(s, kr.cost, vscore, primary_code);
        }
      }
    }
    for (const auto& [s, cost, vscore, pcode] : secondary_texts) {
      auto it = cand_cost.find(s);
      if (it == cand_cost.end()) {
        if (ordered_texts.size() < 16) {
          cand_cost[s] = cost;
          cand_viterbi[s] = vscore;
          cand_code[s] = pcode;
          ordered_texts.push_back(s);
        }
      } else if (better_hypothesis(vscore, cost, cand_viterbi[s], it->second)) {
        it->second = cost;
        cand_viterbi[s] = vscore;
        cand_code[s] = pcode;
      }
    }
    if (ordered_texts.empty()) return;

    std::vector<std::string> texts = std::move(ordered_texts);
    std::vector<float> lm_scores(texts.size(), -1e9f);
    if (session) {
      std::vector<const char*> cstrs;
      cstrs.reserve(texts.size());
      for (const auto& s : texts) cstrs.push_back(s.c_str());
      if (sylm_score_candidates(session, cstrs.data(), cstrs.size(), lm_scores.data(), 0) != 0) {
        return;
      }
    } else {
      for (size_t i = 0; i < texts.size(); ++i) {
        lm_scores[i] = cand_viterbi[texts[i]];
      }
    }

    std::vector<std::pair<float, size_t>> best;
    best.reserve(texts.size() + 2);
    for (size_t i = 0; i < texts.size(); ++i) {
      size_t clen = std::max<size_t>(1, CountUtf8Codepoints(texts[i]));
      float adj = (lm_scores[i] - kRepairEditCostLmWeight * cand_cost[texts[i]]) /
                  static_cast<float>(clen);
      best.push_back({adj, i});
    }
    std::sort(best.begin(), best.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // Unify broken-input repair with surgical homophone Tier-3: if the top repaired sentence still
    // has a surprise spike (e.g. a 2-char phrase in Viterbi hid a single-char composition like
    // 错因纠正 -> 错音纠正), run one fast exact-syllable surgical pass using its repaired syllables.
    if (session && IsTier3Active() && tier3_surgical_ && !best.empty()) {
      const size_t top_i = best[0].second;
      const std::string& top_txt = texts[top_i];
      auto code_it = cand_code.find(top_txt);
      const size_t char_len = CountUtf8Codepoints(top_txt);
      if (code_it != cand_code.end() && code_it->second.size() == char_len &&
          char_len >= 2 && char_len <= 32) {
        std::vector<size_t> cp_offs = Utf8CodepointOffsets(top_txt);
        std::vector<float> prof(char_len, 0.0f);
        if (cp_offs.size() == char_len + 1 &&
            sylm_score_token_profile(session, top_txt.c_str(), prof.data(), char_len) ==
                static_cast<int>(char_len)) {
          size_t worst_idx = 0;
          for (size_t i = 1; i < char_len; ++i) {
            if (prof[i] < prof[worst_idx]) worst_idx = i;
          }
          if (prof[worst_idx] < tier3_patch_spike_thresh_) {
            size_t w_start = 0;
            size_t w_end = char_len;
            if (worst_idx == 0) {
              w_start = 0;
              w_end = std::min<size_t>(char_len, 2);
            } else if (worst_idx + 1 >= char_len) {
              w_start = char_len - 2;
              w_end = char_len;
            } else {
              const float left_p = prof[worst_idx - 1];
              const float right_p = prof[worst_idx + 1];
              if (left_p < kWideWindowNeighborLogp && right_p < kWideWindowNeighborLogp) {
                w_start = worst_idx - 1;
                w_end = worst_idx + 2;
              } else if (right_p < left_p) {
                w_start = worst_idx;
                w_end = worst_idx + 2;
              } else {
                w_start = worst_idx - 1;
                w_end = worst_idx + 1;
              }
            }
            const size_t w_len = w_end - w_start;
            if (w_len > 0 && w_len <= kMaxSurgicalWindow) {
              const std::string prefix = top_txt.substr(0, cp_offs[w_start]);
              const std::string suffix = top_txt.substr(cp_offs[w_end]);
              const char* allow_ptrs[kMaxSurgicalWindow] = {};
              const float* pen_ptrs[kMaxSurgicalWindow] = {};
              bool allow_ok = true;
              for (size_t k = 0; k < w_len; ++k) {
                const SurgicalAllow* allow =
                    GetSurgicalAllow(code_it->second[w_start + k], /*include_neighbors=*/false);
                if (!allow || allow->chars.empty()) {
                  allow_ok = false;
                  break;
                }
                window_pens_[k].assign(allow->exact.size(), 0.0f);
                allow_ptrs[k] = allow->chars.c_str();
                pen_ptrs[k] = window_pens_[k].data();
              }
              if (allow_ok) {
                sylm_hypothesis_t hyps[8] = {};
                int n_hyps = sylm_patch_span(session, prefix.c_str(), allow_ptrs, pen_ptrs, w_len,
                                             suffix.c_str(), tier3_beam_width_, tier3_top_k_, hyps);
                const float top_cost = cand_cost[top_txt];
                const float top_raw_lm = lm_scores[top_i];
                bool added_patch = false;
                for (int hi = 0; hi < n_hyps; ++hi) {
                  if (hyps[hi].text[0] == '\0') continue;
                  std::string ptxt(hyps[hi].text);
                  if (cand_cost.count(ptxt)) continue;
                  if (hyps[hi].score - top_raw_lm <= tier3_homophone_margin_) continue;
                  const size_t new_idx = texts.size();
                  texts.push_back(ptxt);
                  cand_cost[ptxt] = top_cost;
                  float adj = (hyps[hi].score - kRepairEditCostLmWeight * top_cost) /
                              static_cast<float>(char_len);
                  best.push_back({adj, new_idx});
                  added_patch = true;
                }
                if (added_patch) {
                  std::sort(best.begin(), best.end(),
                            [](const auto& a, const auto& b) { return a.first > b.first; });
                }
              }
            }
          }
        }
      }
    }

    // If Rime's pool[0] already produced the #1 neural repair, do not override pool[0] with
    // a lower-scoring #2 repair.
    const size_t emit_n = std::min<size_t>(3, best.size());
    last_repair_input_ = cur_input;
    last_repair_session_ = session;
    last_repair_grammar_ = grammar;
    last_repair_texts_.clear();
    if (!best.empty() && !pool.empty() && pool[0]->text() == texts[best[0].second]) {
      return;
    }
    for (size_t i = 0; i < emit_n; ++i) {
      const std::string& txt = texts[best[i].second];
      if (!pool.empty() && pool[0]->text() == txt) continue;
      last_repair_texts_.push_back(txt);
      out_repairs.push_back(rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair",
                                                             span_start, span_end, txt));
    }
  }

  // Surgical KV-cached local Tier-3 (Mode 5a + Mode 5b, up to 2 passes):
  //   1. Reads 0.003 ms per-char conditional logP profile of Tier-1's winner from cand_pool.
  //   2. Exits immediately if no sharp surprise spike (`min_step >= tier3_patch_spike_thresh_`).
  //   3. Picks a directional 2-3 char window expanding toward the more-surprised neighbor so
  //      broken 2-char words (`添堵` -> `甜度`) are covered rather than grabbing a fluent prefix.
  //   4. Unions exact syllable chars (penalty 0) with 1-edit QWERTY neighbor chars (penalty
  //      -kNeighborPenaltyPerCost * noisy-channel cost) and promotes ONLY when beating Tier-1
  //      top-1 by a strict anti-hijack margin (with a local .sygr known-word guard against
  //      hijacking valid slang/entities into OOV homophones).
  //   5. When pass 1 succeeds, runs at most one follow-up pass to repair a second independent error.
  // Patched candidates carry the syllables of the characters they actually contain, so learning
  // them records the corrected spelling rather than the mistyped one.
  bool MaybeSurgicalPatchTier3(sylm_session_t* session, size_t span_start, size_t span_end,
                               size_t char_len, size_t best_pool_idx, float best_lm,
                               float best_blended, std::vector<size_t>& indices,
                               std::vector<rime::an<rime::Candidate>>& pool,
                               std::vector<std::pair<float, size_t>>& scored) {
    if (char_len < 2 || char_len > 32) return false;
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[best_pool_idx]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match()) return false;

    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return false;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 4);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    std::string cur_text = pool[best_pool_idx]->text();
    rime::Code cur_code = code;
    float cur_lm = best_lm;
    float cur_blended = best_blended;
    bool added_any = false;
    SygrModel* grammar = state().grammar;
    const auto& touch = state().touch_trace;

    for (int pass = 0; pass < 2; ++pass) {
      std::vector<size_t> cp_offs = Utf8CodepointOffsets(cur_text);
      if (cp_offs.size() != char_len + 1) break;

      std::vector<float> prof(char_len, 0.0f);
      int n_prof = sylm_score_token_profile(session, cur_text.c_str(), prof.data(), char_len);
      if (n_prof != static_cast<int>(char_len)) break;

      size_t worst_idx = 0;
      for (size_t i = 1; i < char_len; ++i) {
        if (prof[i] < prof[worst_idx]) worst_idx = i;
      }
      if (prof[worst_idx] >= tier3_patch_spike_thresh_) {
        break;  // High-confidence fluent sentence: 0.003 ms fast exit (no dict load)!
      }

      if (!EnsureDictionaryLoaded()) break;
      if (dict_->tables().empty() || !dict_->primary_table()) break;

      // Directional 2-char (or 3-char when both sides spike) window around worst_idx.
      size_t w_start = 0;
      size_t w_end = char_len;
      if (worst_idx == 0) {
        w_start = 0;
        w_end = std::min<size_t>(char_len, 2);
      } else if (worst_idx + 1 >= char_len) {
        w_start = (char_len >= 2) ? (char_len - 2) : 0;
        w_end = char_len;
      } else {
        const float left_p = prof[worst_idx - 1];
        const float right_p = prof[worst_idx + 1];
        if (left_p < kWideWindowNeighborLogp && right_p < kWideWindowNeighborLogp) {
          w_start = worst_idx - 1;
          w_end = worst_idx + 2;
        } else if (right_p < left_p) {
          w_start = worst_idx;
          w_end = worst_idx + 2;
        } else {
          w_start = worst_idx - 1;
          w_end = worst_idx + 1;
        }
      }
      const size_t w_len = w_end - w_start;
      if (w_len == 0 || w_len > kMaxSurgicalWindow) break;

      const std::string prefix = cur_text.substr(0, cp_offs[w_start]);
      const std::string suffix = cur_text.substr(cp_offs[w_end]);
      const std::string orig_win = cur_text.substr(cp_offs[w_start], cp_offs[w_end] - cp_offs[w_start]);
      const bool orig_win_known_in_sygr =
          (grammar != nullptr) &&
          (SygrWindowPerCharLogp(grammar, orig_win, w_len) > kSygrKnownWindowPerCharLogp);

      const bool allow_neighbor_this_pass =
          (layout_ == Layout::kFullPinyin || IsDoublePinyinLayout(layout_)) &&
          tier3_neighbor_patch_ && (prof[worst_idx] < kNeighborPatchSpikeLogp);
      if (allow_neighbor_this_pass) EnsureSyllableReverseIndex();

      // Input offset of every syllable, so each neighbour edit can find the tap that typed it.
      const std::string cur_input =
          (engine_ && engine_->context()) ? engine_->context()->input() : std::string();
      std::vector<size_t> syl_input_offs;
      if (allow_neighbor_this_pass && !touch.empty() && !cur_input.empty()) {
        const bool is_dp = IsDoublePinyinLayout(layout_);
        syl_input_offs.reserve(char_len + 1);
        size_t acc = 0;
        bool ok_offs = true;
        for (size_t j = 0; j < char_len; ++j) {
          syl_input_offs.push_back(acc);
          if (is_dp) {
            acc += 2;
          } else {
            std::string s = dict_->primary_table()->GetSyllableById(code[j]);
            if (s.empty()) { ok_offs = false; break; }
            acc += s.size();
          }
        }
        if (ok_offs && acc == cur_input.size()) {
          syl_input_offs.push_back(acc);
        } else {
          syl_input_offs.clear();
        }
      }

      const char* allow_ptrs[kMaxSurgicalWindow] = {};
      const float* pen_ptrs[kMaxSurgicalWindow] = {};
      const SurgicalAllow* allows[kMaxSurgicalWindow] = {};
      bool allow_ok = true;
      for (size_t k = 0; k < w_len; ++k) {
        const SurgicalAllow* allow = GetSurgicalAllow(code[w_start + k], allow_neighbor_this_pass);
        if (!allow || allow->chars.empty()) {
          allow_ok = false;
          break;
        }
        ComputeAllowPenalties(*allow, syl_input_offs.empty() ? nullptr : &cur_input,
                              syl_input_offs.empty() ? 0 : syl_input_offs[w_start + k],
                              window_pens_[k], window_edit_pens_[k]);
        allows[k] = allow;
        allow_ptrs[k] = allow->chars.c_str();
        pen_ptrs[k] = window_pens_[k].data();
      }
      if (!allow_ok) break;

      sylm_hypothesis_t hyps[8] = {};
      int n_hyps = sylm_patch_span(session, prefix.c_str(), allow_ptrs, pen_ptrs, w_len,
                                   suffix.c_str(), tier3_beam_width_, tier3_top_k_, hyps);
      if (n_hyps <= 0) break;

      std::string best_pass_text;
      rime::Code best_pass_code;
      float best_pass_blended = cur_blended;
      bool pass_added = false;
      for (int i = 0; i < n_hyps; ++i) {
        if (hyps[i].text[0] == '\0') continue;
        std::string txt(hyps[i].text);
        if (txt == cur_text) continue;
        std::vector<size_t> h_offs = Utf8CodepointOffsets(txt);
        if (h_offs.size() != char_len + 1) continue;

        rime::Code hyp_code = cur_code;
        bool used_neighbor = false;
        bool attributed = true;
        for (size_t k = 0; k < w_len && attributed; ++k) {
          const size_t pos = w_start + k;
          const uint32_t cp = DecodeCodepoint(txt, h_offs[pos], h_offs[pos + 1]);
          const int ci = FindAllowChar(*allows[k], cp);
          if (ci < 0) {
            attributed = false;
          } else if (allows[k]->exact[static_cast<size_t>(ci)]) {
            hyp_code[pos] = code[pos];
          } else {
            used_neighbor = true;
            hyp_code[pos] = BestNeighborSyllable(*allows[k], static_cast<size_t>(ci),
                                                 window_edit_pens_[k]);
          }
        }
        if (!attributed) continue;
        if (!existing.insert(txt).second) continue;
        if (!used_neighbor && char_len < 3) {
          // 2-char exact words are already enumerated by Rime's dictionary + Tier-1 reranking;
          // skipping homophone-only patching prevents short-word hijacks like 谢谢 -> 蟹蟹.
          continue;
        }
        float req_margin = used_neighbor ? tier3_typo_margin_ : tier3_homophone_margin_;
        if (orig_win_known_in_sygr) {
          if (used_neighbor) {
            // Guard known .sygr phrases (e.g. 拖着, 显眼, 图个) against neighbor-key hijacks.
            req_margin += kSygrGuardExtraMargin;
          } else {
            const std::string new_win =
                txt.substr(h_offs[w_start], h_offs[w_end] - h_offs[w_start]);
            if (SygrWindowPerCharLogp(grammar, new_win, w_len) <= kSygrOovWindowPerCharLogp) {
              // Guard valid .sygr slang/entities (e.g. 显眼包, 端侧) against OOV homophone hijacks.
              req_margin += kSygrGuardExtraMargin;
            }
          }
        }
        const float gain = hyps[i].score - cur_lm;
        if (gain <= req_margin) {
          continue;
        }

        auto entry = rime::New<rime::DictEntry>();
        entry->text = txt;
        entry->code = hyp_code;
        entry->preedit = top_phrase->preedit();
        entry->weight = top_phrase->weight() + tier3_prior_offset_;
        auto cand = rime::New<rime::Phrase>(
            top_phrase->language(), used_neighbor ? "songyan_lm_patch" : "songyan_lm_tier3",
            span_start, span_end, entry);
        size_t new_pool_idx = pool.size();
        indices.push_back(new_pool_idx);
        pool.push_back(std::move(cand));
        const float promoted = cur_blended + (gain - req_margin) + 0.01f;
        scored.push_back({promoted, new_pool_idx});
        added_any = true;
        pass_added = true;
        if (promoted > best_pass_blended) {
          best_pass_blended = promoted;
          best_pass_text = std::move(txt);
          best_pass_code = std::move(hyp_code);
        }
      }
      if (!pass_added || best_pass_text.empty() || pass == 1) {
        break;
      }
      // Warm cand_pool with the pass-1 winner so pass 2 can read its updated token profile.
      const char* p2_cstr = best_pass_text.c_str();
      float p2_lm = -1e9f;
      if (sylm_score_candidates(session, &p2_cstr, 1, &p2_lm, /*length_norm=*/0) != 0) {
        break;
      }
      cur_text = std::move(best_pass_text);
      cur_code = std::move(best_pass_code);
      cur_lm = p2_lm;
      cur_blended = best_pass_blended;
    }
    return added_any;
  }

  // Exposes K-best full-sentence paths from Table+.sygr beam=6 Viterbi when Rime's Poet only
  // emitted 1-2 sentences, raising full-sentence Oracle from ~61.5% to ~73.0% (~0.4 ms) and
  // promoting a lattice path above Top-1 only when beating Rime Top-1 by >= 3.2 logP (0 hijacks).
  void MaybeSupplementSentenceLattice(sylm_session_t* session, const SygrModel* grammar,
                                      size_t span_start, size_t span_end, size_t char_len,
                                      size_t& best_pool_idx, float& best_lm, float& best_blended,
                                      std::vector<size_t>& indices,
                                      std::vector<rime::an<rime::Candidate>>& pool,
                                      std::vector<std::pair<float, size_t>>& scored) {
    if (!grammar || char_len < kLatticeMinChars || char_len > kLatticeMaxChars || indices.empty()) {
      return;
    }
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[best_pool_idx]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match()) return;
    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return;
    if (!EnsureDictionaryLoaded()) return;

    std::vector<std::vector<rime::SyllableId>> groups;
    groups.reserve(char_len);
    for (rime::SyllableId sid : code) {
      groups.push_back({sid});
    }
    std::vector<std::string> decoded;
    DecodeSyllableGroupsViterbi(groups, grammar, decoded, /*beam_width=*/6);
    if (decoded.empty()) return;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 8);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    std::vector<std::string> novel;
    novel.reserve(5);
    for (const auto& s : decoded) {
      if (CountUtf8Codepoints(s) == char_len && existing.insert(s).second) {
        novel.push_back(s);
        if (novel.size() >= 5) break;
      }
    }
    if (novel.empty()) return;

    std::vector<const char*> cstrs;
    cstrs.reserve(novel.size());
    for (const auto& s : novel) cstrs.push_back(s.c_str());
    std::vector<float> lm_scores(novel.size(), -1e9f);
    if (sylm_score_candidates(session, cstrs.data(), novel.size(), lm_scores.data(),
                              /*length_norm=*/0) != 0) {
      return;
    }

    const float base_lm = best_lm;
    const float base_blended = best_blended;
    for (size_t i = 0; i < novel.size(); ++i) {
      auto entry = rime::New<rime::DictEntry>();
      entry->text = novel[i];
      entry->code = code;
      entry->preedit = top_phrase->preedit();
      entry->weight = top_phrase->weight();
      auto cand = rime::New<rime::Phrase>(top_phrase->language(), "songyan_lm_lattice", span_start,
                                          span_end, entry);
      size_t new_pool_idx = pool.size();
      indices.push_back(new_pool_idx);
      pool.push_back(std::move(cand));

      const float gain = lm_scores[i] - base_lm;
      float rank_score = base_blended - 0.10f - 0.01f * static_cast<float>(i);
      if (gain >= kLatticePromoteMargin) {
        rank_score = base_blended + (gain - kLatticePromoteMargin) + 0.01f;
        if (rank_score > best_blended) {
          best_blended = rank_score;
          best_lm = lm_scores[i];
          best_pool_idx = new_pool_idx;
        }
      }
      scored.push_back({rank_score, new_pool_idx});
    }
  }

  // Lazily builds top-80 frequent single Hanzi per initial letter ('a'..'z') for context-conditioned
  // pure-initial expansion (~1-2 ms one-time cost, ranked by .sygr unigram when available).
  void EnsureInitialAllowTable(const SygrModel* grammar) {
    if (initial_allow_built_ && (grammar == nullptr || initial_allow_has_grammar_)) return;
    if (!EnsureDictionaryLoaded()) return;
    if (!dict_ || !dict_->primary_table()) return;
    EnsureSyllableReverseIndex();

    // The dictionary sweep is the expensive half and never changes; when a .sygr model loads
    // after the first call only the ranking is redone.
    if (!initial_allow_built_) {
      initial_allow_built_ = true;
      for (const auto& [syl, sid] : syl_to_id_) {
        if (syl.empty() || syl[0] < 'a' || syl[0] > 'z') continue;
        auto& chars_for_initial = initial_chars_[syl[0] - 'a'];
        const std::string& chars = GetAllowedCharsForSyllableId(sid);
        std::vector<size_t> offs = Utf8CodepointOffsets(chars);
        const size_t limit = std::min<size_t>(offs.size() - 1, kMaxCharsPerSyllableInitial);
        for (size_t i = 0; i < limit; ++i) {
          chars_for_initial.insert(chars.substr(offs[i], offs[i + 1] - offs[i]));
        }
      }
    }
    initial_allow_has_grammar_ = (grammar != nullptr);

    for (int idx = 0; idx < 26; ++idx) {
      if (initial_chars_[idx].empty()) continue;
      std::vector<std::pair<double, std::string>> ranked;
      ranked.reserve(initial_chars_[idx].size());
      for (const auto& ch : initial_chars_[idx]) {
        double score = grammar ? sygr_query(grammar, "", ch.c_str(), 0) : 0.0;
        ranked.push_back({score, ch});
      }
      std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      const size_t take = std::min(ranked.size(), kMaxCharsPerInitial);
      initial_allow_cache_[idx].clear();
      for (size_t i = 0; i < take; ++i) {
        initial_allow_cache_[idx].append(ranked[i].second);
      }
    }
  }

  void MaybeExpandContextInitials(sylm_session_t* session, const SygrModel* grammar,
                                  const std::string& cur_input, size_t span_start, size_t span_end,
                                  float best_lm, float best_blended, std::vector<size_t>& indices,
                                  std::vector<rime::an<rime::Candidate>>& pool,
                                  std::vector<std::pair<float, size_t>>& scored) {
    const size_t n = cur_input.size();
    if (n < 3 || n > 6) return;
    EnsureInitialAllowTable(grammar);

    std::vector<const char*> allow_ptrs(n);
    for (size_t i = 0; i < n; ++i) {
      int idx = cur_input[i] - 'a';
      if (idx < 0 || idx >= 26 || initial_allow_cache_[idx].empty()) return;
      allow_ptrs[i] = initial_allow_cache_[idx].c_str();
    }

    sylm_hypothesis_t hyps[6] = {};
    int n_hyps = sylm_patch_span(session, "", allow_ptrs.data(), nullptr, n, "",
                                 /*beam_width=*/6, /*top_k=*/4, hyps);
    if (n_hyps <= 0) return;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 4);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    int added = 0;
    for (int i = 0; i < n_hyps && added < 2; ++i) {
      if (hyps[i].text[0] == '\0') continue;
      std::string txt(hyps[i].text);
      if (CountUtf8Codepoints(txt) != n) continue;
      if (!existing.insert(txt).second) continue;

      auto cand =
          rime::New<rime::SimpleCandidate>("songyan_lm_initials", span_start, span_end, txt);
      size_t new_pool_idx = pool.size();
      indices.push_back(new_pool_idx);
      pool.push_back(std::move(cand));

      const float gain = hyps[i].score - best_lm;
      const float rank_score = (gain >= kInitialPromoteMargin)
                                   ? (best_blended + (gain - kInitialPromoteMargin) + 0.01f)
                                   : (best_blended - 0.05f - 0.01f * static_cast<float>(added));
      scored.push_back({rank_score, new_pool_idx});
      ++added;
    }
  }

  // Runs legacy whole-sentence Tier-3 constrained pinyin-to-hanzi generation (`tier3_surgical: false`).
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

  // One QWERTY slip from a typed syllable to another dictionary syllable.
  struct NeighborEdit {
    rime::SyllableId sid;  // Syllable the slipped keys spell.
    uint8_t key_offset;    // Key index within the typed syllable (or its Xiaohe code).
    char typed;            // Key the typed syllable has at key_offset.
    char neighbor;         // Adjacent key that spells `sid` instead.
    bool is_swap;          // Xiaohe transposition: fixed cost, no touch re-weighting.
    float base_dist;       // Key-centre distance of typed -> neighbor.
  };

  // Surgical allow list for one syllable position: the syllable's own characters plus (optionally)
  // characters of its neighbour-key syllables. Cached per syllable; touch offsets only change the
  // per-edit penalties computed on top of it by ComputeAllowPenalties().
  struct SurgicalAllow {
    std::string chars;  // UTF-8, one entry per unique character.
    std::vector<uint8_t> exact;  // Per character: spelled by the typed syllable itself.
    std::vector<std::pair<uint32_t, uint32_t>> by_codepoint;  // (codepoint, index), sorted.
    std::vector<NeighborEdit> edits;
    std::vector<uint32_t> edit_begin;  // Per character offsets into edit_ids (size chars + 1).
    std::vector<uint16_t> edit_ids;
  };

  static uint32_t DecodeCodepoint(const std::string& s, size_t begin, size_t end) {
    if (begin >= end || end > s.size()) return 0;
    const unsigned char b0 = static_cast<unsigned char>(s[begin]);
    const size_t len = end - begin;
    uint32_t cp = (len == 1) ? b0 : (len == 2) ? (b0 & 0x1Fu) : (len == 3) ? (b0 & 0x0Fu)
                                                                           : (b0 & 0x07u);
    for (size_t i = begin + 1; i < end; ++i) {
      cp = (cp << 6) | (static_cast<unsigned char>(s[i]) & 0x3Fu);
    }
    return cp;
  }

  static int FindAllowChar(const SurgicalAllow& allow, uint32_t cp) {
    auto it = std::lower_bound(allow.by_codepoint.begin(), allow.by_codepoint.end(),
                               std::make_pair(cp, 0u));
    if (it == allow.by_codepoint.end() || it->first != cp) return -1;
    return static_cast<int>(it->second);
  }

  // Syllable of the neighbour edit that admitted character `ci` with the best penalty.
  static rime::SyllableId BestNeighborSyllable(const SurgicalAllow& allow, size_t ci,
                                               const std::vector<float>& edit_pens) {
    rime::SyllableId best_sid = allow.edits[allow.edit_ids[allow.edit_begin[ci]]].sid;
    float best_pen = -1e30f;
    for (uint32_t j = allow.edit_begin[ci]; j < allow.edit_begin[ci + 1]; ++j) {
      const uint16_t e = allow.edit_ids[j];
      if (edit_pens[e] > best_pen) {
        best_pen = edit_pens[e];
        best_sid = allow.edits[e].sid;
      }
    }
    return best_sid;
  }

  // Per-character prior penalties for `allow`. When `cur_input` is given, each neighbour edit
  // uses the touch offset of the key it replaces (input_offset + key_offset) if that tap was
  // recorded; every other edit keeps the static key-centre distance.
  void ComputeAllowPenalties(const SurgicalAllow& allow, const std::string* cur_input,
                             size_t input_offset, std::vector<float>& pens,
                             std::vector<float>& edit_pens) const {
    const auto& touch = state().touch_trace;
    edit_pens.resize(allow.edits.size());
    for (size_t e = 0; e < allow.edits.size(); ++e) {
      const NeighborEdit& ed = allow.edits[e];
      float cost = songyan_lm::kRepairCostSwap;
      if (!ed.is_swap) {
        float dx = 0.0f, dy = 0.0f;
        const size_t at = input_offset + ed.key_offset;
        if (cur_input && at < cur_input->size() && (*cur_input)[at] == ed.typed) {
          songyan_lm::LookupTouchOffset(touch, *cur_input, at, dx, dy);
        }
        cost = TouchAdjustedNeighborDist(ed.typed, ed.neighbor, ed.base_dist, dx, dy);
      }
      edit_pens[e] = -kNeighborPenaltyPerCost * cost;
    }
    const size_t n_chars = allow.exact.size();
    pens.resize(n_chars);
    for (size_t i = 0; i < n_chars; ++i) {
      float pen = allow.exact[i] ? 0.0f : -1e30f;
      for (uint32_t j = allow.edit_begin[i]; j < allow.edit_begin[i + 1]; ++j) {
        pen = std::max(pen, edit_pens[allow.edit_ids[j]]);
      }
      pens[i] = pen;
    }
  }

  // Lazily builds and caches exact (+ optional 1-edit QWERTY neighbor) allowed characters per
  // syllable ID, avoiding per-keystroke dictionary scans and hash-map rebuilds.
  const SurgicalAllow* GetSurgicalAllow(rime::SyllableId sid, bool include_neighbors) {
    auto& cache = include_neighbors ? sid_neighbor_allow_cache_ : sid_exact_allow_cache_;
    auto cit = cache.find(sid);
    if (cit != cache.end()) return &cit->second;

    const std::string& exact_chars = GetAllowedCharsForSyllableId(sid);
    if (exact_chars.empty()) return nullptr;

    SurgicalAllow entry;
    std::unordered_map<uint32_t, uint32_t> index;
    std::vector<std::vector<uint16_t>> contributions;
    auto append_chars = [&](const std::string& chars_utf8, size_t max_take, int edit_id) {
      std::vector<size_t> offs = Utf8CodepointOffsets(chars_utf8);
      const size_t take = std::min(offs.size() - 1, max_take);
      for (size_t i = 0; i < take; ++i) {
        const uint32_t cp = DecodeCodepoint(chars_utf8, offs[i], offs[i + 1]);
        auto [it, inserted] = index.emplace(cp, static_cast<uint32_t>(entry.exact.size()));
        if (inserted) {
          entry.chars.append(chars_utf8, offs[i], offs[i + 1] - offs[i]);
          entry.exact.push_back(0);
          contributions.emplace_back();
        }
        if (edit_id < 0) {
          entry.exact[it->second] = 1;
        } else {
          contributions[it->second].push_back(static_cast<uint16_t>(edit_id));
        }
      }
    };
    append_chars(exact_chars, kMaxSurgicalExactChars, -1);

    if (include_neighbors && dict_ && dict_->primary_table()) {
      std::string syl = dict_->primary_table()->GetSyllableById(sid);
      auto add_edit = [&](rime::SyllableId nsid, size_t off, char typed, char nb, bool is_swap,
                          float dist) {
        const int edit_id = static_cast<int>(entry.edits.size());
        entry.edits.push_back({nsid, static_cast<uint8_t>(off), typed, nb, is_swap, dist});
        append_chars(GetAllowedCharsForSyllableId(nsid), kMaxSurgicalNeighborChars, edit_id);
      };
      if (IsDoublePinyinLayout(layout_)) {
        const std::string fc = CanonicalSyllableToDoublePinyin(syl, layout_);
        if (fc.size() == 2) {
          for (size_t off = 0; off < 2; ++off) {
            for (const auto& nb : GetQwertyNeighbors(fc[off])) {
              std::string mut = fc;
              mut[off] = nb.key;
              auto fit = flypy_to_sids_.find(mut);
              if (fit == flypy_to_sids_.end()) continue;
              for (rime::SyllableId nsid : fit->second) {
                add_edit(nsid, off, fc[off], nb.key, false, nb.dist);
              }
            }
          }
          if (fc[0] != fc[1]) {
            auto fit = flypy_to_sids_.find(std::string{fc[1], fc[0]});
            if (fit != flypy_to_sids_.end()) {
              for (rime::SyllableId nsid : fit->second) add_edit(nsid, 0, fc[0], fc[1], true, 0.0f);
            }
          }
        }
      } else if (layout_ == Layout::kFullPinyin) {
        for (size_t off = 0; off < syl.size(); ++off) {
          for (const auto& nb : GetQwertyNeighbors(syl[off])) {
            std::string mut = syl;
            mut[off] = nb.key;
            auto sit = syl_to_id_.find(mut);
            if (sit != syl_to_id_.end()) add_edit(sit->second, off, syl[off], nb.key, false, nb.dist);
          }
        }
        // Handle Pinyin i-glide contraction/expansion on initial t <-> y slips
        // (e.g. tian <-> yan, tiao <-> yao, tie <-> ye) that equal-length substitution misses.
        if (syl.size() >= 3 && syl[0] == 't' && syl[1] == 'i') {
          std::string mut = "y" + syl.substr(2);
          auto sit = syl_to_id_.find(mut);
          if (sit != syl_to_id_.end()) add_edit(sit->second, 0, 't', 'y', false, 1.0f);
        } else if (syl.size() >= 2 && syl[0] == 'y') {
          std::string mut = "ti" + syl.substr(1);
          auto sit = syl_to_id_.find(mut);
          if (sit != syl_to_id_.end()) add_edit(sit->second, 0, 'y', 't', false, 1.0f);
        }
      }
    }

    entry.edit_begin.reserve(contributions.size() + 1);
    entry.edit_begin.push_back(0);
    for (const auto& c : contributions) {
      entry.edit_ids.insert(entry.edit_ids.end(), c.begin(), c.end());
      entry.edit_begin.push_back(static_cast<uint32_t>(entry.edit_ids.size()));
    }
    entry.by_codepoint.assign(index.begin(), index.end());
    std::sort(entry.by_codepoint.begin(), entry.by_codepoint.end());
    entry.chars.shrink_to_fit();
    auto [ins_it, _] = cache.emplace(sid, std::move(entry));
    return &ins_it->second;
  }

  rime::connection commit_conn_;
  rime::connection prop_conn_;
  std::unique_ptr<rime::Dictionary> dict_;
  bool dict_attempted_ = false;
  std::unordered_map<rime::SyllableId, std::string> sid_chars_cache_;
  std::unordered_map<rime::SyllableId, SurgicalAllow> sid_exact_allow_cache_;
  std::unordered_map<rime::SyllableId, SurgicalAllow> sid_neighbor_allow_cache_;
  // Per-keystroke scratch for the surgical window, reused to avoid allocation.
  std::vector<float> window_pens_[kMaxSurgicalWindow];
  std::vector<float> window_edit_pens_[kMaxSurgicalWindow];
  std::unordered_map<std::string, rime::SyllableId> syl_to_id_;
  std::unordered_map<std::string, std::vector<rime::SyllableId>> flypy_to_sids_;
  songyan_lm::RepairLexicon repair_lexicon_;
  bool syl_index_built_ = false;
  std::unique_ptr<songyan::ime::SpellingIndex> compact_;
  bool compact_csw_ = false;
  std::string schema_id_;
  Layout layout_ = Layout::kOther;
  size_t seg_start_ = 0;
  size_t seg_end_ = 0;
  std::string prev_input_;
  std::chrono::steady_clock::time_point last_shrink_time_{};
  uint32_t shrink_streak_ = 0;
  std::string last_tier3_input_;
  std::string last_repair_input_;
  std::vector<std::string> last_repair_texts_;
  const sylm_session_t* last_repair_session_ = nullptr;
  const SygrModel* last_repair_grammar_ = nullptr;
  bool schema_tier3_enabled_ = false;
  bool schema_tier3_on_demand_ = false;
  bool tier3_surgical_ = true;
  bool tier3_neighbor_patch_ = true;
  bool typo_repair_enabled_ = true;
  int tier3_beam_width_ = 4;
  int tier3_top_k_ = 4;
  // Candidate length bounds in characters (one per syllable for Chinese candidates).
  int tier3_min_chars_ = 2;
  int tier3_max_chars_ = 32;
  double tier3_prior_offset_ = 0.0;
  double tier3_sync_margin_ = 2.5;
  double tier3_sync_min_avg_lm_ = -3.2;
  float tier3_patch_spike_thresh_ = -7.5f;
  float tier3_homophone_margin_ = 3.5f;
  float tier3_typo_margin_ = 3.0f;
  float sygr_skip_margin_ = 10.0f;
  bool schema_uses_sygr_ = false;
  bool initial_allow_built_ = false;
  bool initial_allow_has_grammar_ = false;
  std::unordered_set<std::string> initial_chars_[26];
  std::string initial_allow_cache_[26];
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
        ResetBackspaceStreak(state());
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
    if (key_event.release()) return rime::kNoop;
    const int keycode = key_event.keycode();
    auto& st = state();
    if (keycode == XK_BackSpace) {
      const auto now = std::chrono::steady_clock::now();
      const bool rapid =
          st.consecutive_backspaces > 0 &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - st.last_backspace_time)
                  .count() <= kRapidBackspaceWindowMs;
      st.consecutive_backspaces = rapid ? (st.consecutive_backspaces + 1) : 1;
      st.last_backspace_time = now;
      st.last_key_was_backspace.store(true, std::memory_order_release);

      // If deleting already-committed text immediately after a commit, track how many chars were
      // deleted so erasing the full last commit suppresses that rejected candidate on retype.
      auto* ctx = engine_->context();
      if (ctx && ctx->composition().empty() && st.last_committed_chars > 0 &&
          std::chrono::duration_cast<std::chrono::seconds>(now - st.last_commit_time).count() <=
              6) {
        ++st.deleted_committed_chars;
        if (st.deleted_committed_chars == st.last_committed_chars &&
            !st.last_committed_text.empty()) {
          st.suppressed_candidate = st.last_committed_text;
          st.suppressed_until = now + std::chrono::seconds(15);
          // Undo the recency increment for the rejected candidate.
          auto rit = st.session_phrase_counts.find(st.last_committed_text);
          if (rit != st.session_phrase_counts.end() && rit->second > 0) {
            --rit->second;
          }
        }
      }
    } else {
      ResetBackspaceStreak(st);
    }
    if (keycode == XK_BackSpace || keycode == XK_Escape) {
      if (keycode == XK_Escape) {
        st.touch_trace.clear();
      }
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
        st.pending_keys.load(std::memory_order_acquire) > 0 ||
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
#if defined(RIME_GRAMMAR_HAS_GRAPH_PREFETCH) && (defined(__APPLE__) || defined(__ANDROID__))
class SongyanGrammarComponent : public rime::Grammar, public rime::GrammarGraphPrefetch {
#else
class SongyanGrammarComponent : public rime::Grammar {
#endif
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

#if defined(RIME_GRAMMAR_HAS_GRAPH_PREFETCH) && (defined(__APPLE__) || defined(__ANDROID__))
  bool WantsGraphPrefetch() const override {
    return use_sygr_ && state().enabled.load(std::memory_order_acquire) &&
           sygr_wants_graph_prefetch(state().grammar);
  }

  void PrefetchGraph(const std::vector<std::string>& contexts,
                     const std::vector<const std::string*>& words) const override {
    sygr_prefetch_graph(state().grammar, contexts, words);
  }
#endif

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
  if (!sylm_path || sylm_path[0] == '\0') {
    state().last_model_status = SYLM_LOAD_UNREADABLE;
    return -1;
  }
  sylm_load_status_t status = SYLM_LOAD_UNREADABLE;
  sylm_model_t* m = sylm_model_load_mmap_ex(sylm_path, &status);
  if (!m) {
    state().last_model_status = status;
    return -2;
  }
  sylm_session_t* s = sylm_session_create_ex(m, &status);
  if (!s) {
    sylm_model_free(m);
    state().last_model_status = status;
    return -3;
  }
  state().model = m;
  state().session = s;
  state().last_model_status = SYLM_LOAD_OK;
  return 0;
}

SYLM_API void sylm_rime_unload_model(void) {
  auto& st = state();
  st.last_predictions.clear();
  st.context_utf8.clear();
  st.last_commit_record = nullptr;
  ClearSessionPersonalization(st);
  if (st.session) {
    sylm_session_free(st.session);
    st.session = nullptr;
  }
  if (st.model) {
    sylm_model_free(st.model);
    st.model = nullptr;
  }
  st.last_model_status = SYLM_LOAD_OK;
}

SYLM_API int sylm_rime_is_loaded(void) {
  return (state().model != nullptr && state().session != nullptr) ? 1 : 0;
}

SYLM_API sylm_load_status_t sylm_rime_last_model_status(void) {
  return state().last_model_status;
}

SYLM_API sylm_session_t* sylm_rime_create_review_session(void) {
  // A correction must not advance the cursor or replace the keyboard's cached prefix.
  return sylm_rime_current_session() ? sylm_session_create(state().model) : nullptr;
}

SYLM_API sylm_session_t* sylm_rime_current_session(void) {
  return state().enabled.load(std::memory_order_acquire) ? state().session : nullptr;
}

SYLM_API void sylm_rime_set_enabled(int enabled) {
  state().enabled.store(enabled != 0, std::memory_order_release);
  if (!enabled) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
    // The native keyboard can disable scoring without changing a Rime property.
    sylm_rime_trim_memory();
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

static int SetCursorContext(const char* utf8_before_cursor, size_t byte_len, bool native_window) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  std::string incoming(utf8_before_cursor ? utf8_before_cursor : "", byte_len);

  // Deduplicate and preserve sliding-window KV-cache across host echo callbacks:
  // after OnCommitFromNotifier already advanced st.context_utf8 (and transferred cand_pool KV),
  // UIKit/Android may fire a delayed context sync with a fixed-length trailing slice (e.g. 96 chars).
  // Skipping exact/suffix-identical echoes or appending only the delta avoids thrashing the cache.
  if (!native_window && !incoming.empty() && !st.context_utf8.empty()) {
    if (incoming == st.context_utf8) {
      return static_cast<int>(st.context_utf8.size());
    }
    const size_t min_len = std::min(incoming.size(), st.context_utf8.size());
    if (min_len >= 48) {
      if (st.context_utf8.size() > incoming.size() &&
          st.context_utf8.compare(st.context_utf8.size() - incoming.size(), incoming.size(),
                                  incoming) == 0) {
        return static_cast<int>(st.context_utf8.size());
      }
      if (incoming.size() > st.context_utf8.size() &&
          incoming.compare(incoming.size() - st.context_utf8.size(), st.context_utf8.size(),
                           st.context_utf8) == 0) {
        return static_cast<int>(st.context_utf8.size());
      }
    }
    // Check if incoming overlaps the tail of st.context_utf8 (>= 24 bytes) with a new suffix:
    // append only the delta so sylm_session_set_context stays on the incremental KV-cache path.
    constexpr size_t kMinOverlap = 24;
    if (st.context_utf8.size() >= kMinOverlap && incoming.size() > kMinOverlap) {
      const size_t probe_len = std::min<size_t>(48, st.context_utf8.size());
      const std::string tail_probe = st.context_utf8.substr(st.context_utf8.size() - probe_len);
      size_t pos = incoming.rfind(tail_probe);
      if (pos != std::string::npos) {
        size_t delta_start = pos + probe_len;
        if (delta_start < incoming.size()) {
          st.context_utf8.append(incoming, delta_start, incoming.size() - delta_start);
          if (st.context_utf8.size() > kMaxContextBytes) {
            TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
          }
          st.last_commit_record = nullptr;
          return sylm_session_set_context(st.session, st.context_utf8.data(),
                                          st.context_utf8.size());
        }
        return static_cast<int>(st.context_utf8.size());
      }
    }
    // Backward-delete sliding-window preservation: when deleting already-committed text in a long
    // (>96-char) document shifts the host's trailing slice left by 1 char, locate incoming's tail
    // inside st.context_utf8 and truncate in place so sylm_session_set_context keeps the cached
    // prefix KV-cache (1 token step instead of a full 96-token prefill on every backspace).
    if (st.context_utf8.size() >= kMinOverlap && incoming.size() >= kMinOverlap) {
      const size_t probe_len = std::min<size_t>(48, incoming.size());
      size_t probe_start = incoming.size() - probe_len;
      while (probe_start < incoming.size() &&
             (static_cast<unsigned char>(incoming[probe_start]) & 0xC0) == 0x80) {
        ++probe_start;
      }
      if (incoming.size() - probe_start >= kMinOverlap) {
        const std::string tail_probe = incoming.substr(probe_start);
        size_t pos = st.context_utf8.rfind(tail_probe);
        if (pos != std::string::npos) {
          size_t new_end = pos + tail_probe.size();
          if (new_end >= kMinOverlap && new_end < st.context_utf8.size()) {
            st.context_utf8.resize(new_end);
            st.last_commit_record = nullptr;
            return sylm_session_set_context(st.session, st.context_utf8.data(),
                                            st.context_utf8.size());
          }
        }
      }
    }
  }

  st.context_utf8 = std::move(incoming);
  if (st.context_utf8.size() > kMaxContextBytes) {
    TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
  }
  st.last_commit_record = nullptr;
  return sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len) {
  return SetCursorContext(utf8_before_cursor, byte_len, false);
}

SYLM_API int sylm_rime_set_native_context(const char* context) {
  return SetCursorContext(context, std::strlen(context), true);
}

SYLM_API void sylm_rime_pause_for_dictation(void) {
  state().last_predictions.clear();
  state().context_utf8.clear();
  state().last_commit_record = nullptr;
  if (state().session) sylm_session_trim_memory(state().session);
}

SYLM_API void sylm_rime_trim_memory(void) {
  sylm_rime_pause_for_dictation();
  ClearSessionPersonalization(state());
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

SYLM_API const SygrModel* sylm_rime_current_grammar(void) {
  return state().grammar;
}

SYLM_API int sylm_rime_load_grammar(const char* sygr_path) {
  sylm_rime_unload_grammar();
  if (!sygr_path || sygr_path[0] == '\0') {
    state().last_grammar_status = SYLM_LOAD_UNREADABLE;
    return -1;
  }
  sylm_load_status_t status = SYLM_LOAD_UNREADABLE;
  SygrModel* g = sygr_model_load_mmap_ex(sygr_path, &status);
  if (!g) {
    state().last_grammar_status = status;
    return -2;
  }
  state().grammar = g;
  state().last_grammar_status = SYLM_LOAD_OK;
  return 0;
}

SYLM_API void sylm_rime_unload_grammar(void) {
  auto& st = state();
  if (st.grammar) {
    sygr_model_free(st.grammar);
    st.grammar = nullptr;
  }
  st.last_grammar_status = SYLM_LOAD_OK;
}

SYLM_API sylm_load_status_t sylm_rime_last_grammar_status(void) {
  return state().last_grammar_status;
}

}  // extern "C"
