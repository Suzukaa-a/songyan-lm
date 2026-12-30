// Original Songyan implementation; GPL-3.0-only (see repository LICENSE).
// The dictionary interface, with RimeTableLexicon reading the deployed tables, the user
// dictionary and OpenCC.
#ifndef SONGYAN_IME_LEXICON_H_
#define SONGYAN_IME_LEXICON_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "songyan_ime_syllables.h"

namespace songyan::ime {

struct SyllableLattice;

struct ImeGeneration {
  const std::atomic<uint64_t>& current;
  uint64_t expected;
  bool stale() const { return current.load(std::memory_order_acquire) != expected; }
};

inline constexpr size_t kShortPhraseScanLimit = 48;

struct LexiconEntry {
  std::string text;
  float log_prob = -10.0f;
  bool is_user_word = false;
  uint32_t commit_count = 0;
};

// A prism lookup covers many readings. Keep the selected reading with the
// word so that a shortcut and its full spelling share one learning record.
struct AbbrevPhrase : LexiconEntry {
  std::vector<uint16_t> syllable_ids;
};

struct EnglishEntry {
  std::string text;       // Display form (e.g. "GitHub", "Docker", "meeting").
  std::string lower;      // Lowercase lookup key.
  float log_prob = -10.0f;
  bool exact_match = false;
};

// Below sentence length, the keyboard can offer an indexed word without
// fitting a sentence or touching cold grammar pages on every keystroke.
inline constexpr size_t kMinSentenceSpellingKeys = 7;

// Add at most two exact readings. Reserve four more T9 spelling slots only
// when the entire grammar beam favours a repair over literal readings.
inline constexpr size_t kMinExactSentenceKeys = 20;
inline constexpr size_t kSpellingChoices = 8;
inline constexpr size_t kExactChoices = 2;
inline constexpr size_t kFuzzyChoices = 3;
inline constexpr size_t kT9RepairChoices = 4;

enum class SpellingSearch { kWord, kSentence, kInitials, kSentenceWithExact, kKeypadTerm };

struct SpellingMatch {
  std::string text;
  std::vector<uint16_t> ids;
  float logp = 0;
  float edit = 0;
  float lexical_logp = 0;
  size_t tail_offset = 0;  // Byte offset of the last dictionary entry.
  double grammar_sum = 0;  // Before blending with dictionary weights or charging for edits.
  uint64_t text_hash = 0;  // Set on the search's partial sentences only.
  float score() const { return logp - 6.f * edit; }
};

inline constexpr size_t kMaxReviewSyllables = 64;

struct SentenceAlternative {
  std::string text;
  std::vector<uint16_t> ids;
  bool single;
  float grammar_delta;
  float priority;
};

// UTF-16 offsets within the draft window supplied by the caller.
struct VoiceChoice {
  int32_t start;
  int32_t end;
  std::string replacement;
  std::string label;
};

// Abstract lexicon backing all 4 Songyan input modes (Mandarin + Jyutping + EN/CSW).
class IImeLexicon {
 public:
  virtual ~IImeLexicon() = default;

  virtual std::vector<VoiceChoice> VoiceChoices(std::string_view, int32_t, int32_t, int32_t) {
    return {};
  }

  virtual std::vector<SentenceAlternative> SentenceAlternatives(
      std::string_view, const std::string&, const std::vector<uint16_t>&,
      const std::vector<float>&, const ImeGeneration&) const {
    return {};
  }

  // Older schemes have no syllable index and continue using the original lattice.
  virtual std::vector<SpellingMatch> LookupSpellings(std::string_view, const std::string&,
                                                     const ImeGeneration&, SpellingSearch,
                                                     const SyllableLattice* = nullptr) const {
    return {};
  }

  // Looks up multi-syllable words (len >= 1) in the active primary dictionary.
  virtual void LookupWords(InputMode mode,
                           const uint16_t* syllable_ids,
                           size_t len,
                           size_t max_results,
                           std::vector<LexiconEntry>& out) const = 0;

  // Looks up single characters for `syllable_id` with lazy unbounded pagination.
  virtual void LookupSingleChars(InputMode mode,
                                 uint16_t syllable_id,
                                 size_t offset,
                                 size_t limit,
                                 std::vector<LexiconEntry>& out,
                                 bool& has_more) const = 0;

  // Looks up user-learned words matching the canonical syllable sequence.
  virtual void LookupUserWords(InputMode mode,
                               const uint16_t* syllable_ids,
                               size_t len,
                               size_t max_results,
                               std::vector<LexiconEntry>& out) const = 0;

  // Looks up full-span multi-syllable 简拼 (initial abbreviation) phrases directly via the
  // compiled Prism+Table trie (`yyds` -> `永远都是`, `sjh` -> `手机号`, `xswl` -> `笑死我了`)
  // without combinatorial syllable expansion.
  virtual void LookupAbbrevPhrases(InputMode mode,
                                   std::string_view raw_code,
                                   size_t max_results,
                                   bool include_user_words,
                                   std::vector<AbbrevPhrase>& out) const {
    (void)mode;
    (void)raw_code;
    (void)include_user_words;
    (void)max_results;
    out.clear();
  }

  // Looks up English / CSW tokens either by direct lowercase ASCII (`folded_t9 = false`)
  // or by 9-key digit string (`folded_t9 = true`).
  virtual void LookupEnglish(std::string_view key,
                             bool folded_t9,
                             bool exact_only,
                             size_t max_results,
                             std::vector<EnglishEntry>& out) const = 0;

  // Returns bigram log-probability boost for `prev_word -> cur_word` (0 if none).
  virtual float LookupBigram(std::string_view, std::string_view) const { return 0.f; }

  // Records a committed phrase into user learning (strictly NO-OP if privacy_guard).
  virtual void RecordCommit(InputMode mode,
                            std::string_view text,
                            const std::vector<uint16_t>& canonical_syllables,
                            bool privacy_guard) = 0;

  // Forgets/deletes a user-learned word (returns true if removed).
  virtual bool ForgetUserWord(InputMode mode,
                              std::string_view text,
                              const std::vector<uint16_t>& canonical_syllables) {
    (void)mode;
    (void)text;
    (void)canonical_syllables;
    return false;
  }

  // Looks up emoji suggestions for a word when the schema's emoji option is active.
  virtual void LookupEmoji(std::string_view text,
                           size_t max_results,
                           std::vector<std::string>& out) const {
    (void)text;
    (void)max_results;
    out.clear();
  }

  // Looks up exact matches in `custom_phrase.txt` (if loaded).
  virtual void LookupCustomPhrases(std::string_view raw_code,
                                   size_t max_results,
                                   std::vector<LexiconEntry>& out) const {
    (void)raw_code;
    (void)max_results;
    out.clear();
  }

  // Converts Simplified <-> Traditional / HK / TW display text via OpenCC.
  // Underlying canonical_syllables are NEVER overwritten by this conversion.
  virtual std::string ConvertScript(std::string_view text) const = 0;

  // Refreshes live session options (OpenCC script & emoji toggles) without clearing state.
  virtual void RefreshSessionOptions(uintptr_t rime_session_id) { (void)rime_session_id; }

  // The regular lookup resolves these whole readings and scores their words.
  virtual std::vector<std::vector<uint16_t>> LookupLongReadings(
      const SyllableLattice&, size_t, size_t, bool) const { return {}; }
};

// Fast in-memory lexicon for host unit tests, CI benchmarks, and standalone tools.
class InMemoryImeLexicon final : public IImeLexicon {
 public:
  InMemoryImeLexicon() = default;

  void AddWord(InputMode mode, const std::vector<std::string>& syllables,
               std::string text, float log_prob);
  void AddWordByIds(InputMode mode, const std::vector<uint16_t>& ids,
                    std::string text, float log_prob);
  void AddEnglishWord(std::string text, float log_prob);
  void AddBigram(std::string prev_word, std::string cur_word, float log_prob);
  void SetScriptConverter(std::function<std::string(std::string_view)> fn);

  size_t UserCommitCount(InputMode mode, const std::vector<std::string>& syllables,
                         std::string_view text) const;

  void LookupWords(InputMode mode,
                   const uint16_t* syllable_ids,
                   size_t len,
                   size_t max_results,
                   std::vector<LexiconEntry>& out) const override;

  void LookupSingleChars(InputMode mode,
                         uint16_t syllable_id,
                         size_t offset,
                         size_t limit,
                         std::vector<LexiconEntry>& out,
                         bool& has_more) const override;

  void LookupUserWords(InputMode mode,
                       const uint16_t* syllable_ids,
                       size_t len,
                       size_t max_results,
                       std::vector<LexiconEntry>& out) const override;

  void LookupEnglish(std::string_view key,
                     bool folded_t9,
                     bool exact_only,
                     size_t max_results,
                     std::vector<EnglishEntry>& out) const override;

  float LookupBigram(std::string_view prev_word,
                     std::string_view cur_word) const override;

  void RecordCommit(InputMode mode,
                    std::string_view text,
                    const std::vector<uint16_t>& canonical_syllables,
                    bool privacy_guard) override;

  bool ForgetUserWord(InputMode mode,
                      std::string_view text,
                      const std::vector<uint16_t>& canonical_syllables) override;

  std::string ConvertScript(std::string_view text) const override;

 private:
  struct UserRecord {
    std::string text;
    uint32_t commits = 0;
    uint64_t last_tick = 0;
  };

  struct EnItem {
    std::string text;
    std::string lower;
    std::string digits;
    float log_prob = -10.0f;
  };

  static std::string PackKey(bool jyutping, const uint16_t* ids, size_t len);

  std::unordered_map<std::string, std::vector<LexiconEntry>> dict_;
  std::unordered_map<std::string, std::vector<UserRecord>> user_db_;
  std::unordered_map<std::string, float> bigrams_;
  std::vector<EnItem> en_words_;
  std::unordered_map<std::string, std::vector<size_t>> en_by_lower_;
  std::unordered_map<std::string, std::vector<size_t>> en_by_digits_;
  std::function<std::string(std::string_view)> script_converter_;
  uint64_t tick_ = 0;
};

#ifdef SONGYAN_IME_WITH_RIME
struct RimeSessionBindingInfo {
  bool valid = false;
  std::string schema_id;
  InputMode mode = InputMode::kPinyin26;
  DoublePinyinLayout dp_layout = DoublePinyinLayout::kXiaohe;
  uint8_t allowed_packs = kPackCmn | kPackEn;
  uint32_t fuzzy_flags = kFuzzyNone;
  bool enable_csw = true;
  bool enable_typo = true;
  bool enable_date_triggers = true;
  bool enable_emoji = false;
  bool privacy_guard = false;
  std::string context_left;
};

// Reads live mutable options (privacy_guard, emoji, csw, typo, date_triggers, context_left)
// from a live Rime session without rebinding or clearing composition.
bool ReadRimeSessionOptions(uintptr_t rime_session_id,
                            InputMode mode,
                            RimeSessionBindingInfo* out_info);

// Resolve the live layout before borrowing the composer's dictionary.
std::shared_ptr<IImeLexicon> ResolveVoiceLexicon(uintptr_t rime_session_id,
                                                  const std::shared_ptr<IImeLexicon>& bound,
                                                  std::string_view bound_schema);

// Phase 1/2 zero-copy adapter over a live rime::Session (`rime::Service::instance()
// .GetSession(rime_session_id)`): binds primary `rime::Dictionary` tables,
// `rime::UserDictionary`, `songyan_en` dictionary and OpenCC converter. The grammar
// is resolved at lookup time because it may change after binding. Returns nullptr
// for unsupported schemas or a missing primary table.
std::shared_ptr<IImeLexicon> CreateRimeTableLexiconForSession(
    uintptr_t rime_session_id,
    bool is_t9_layout,
    RimeSessionBindingInfo* out_info = nullptr);
#endif

}  // namespace songyan::ime

#endif  // SONGYAN_IME_LEXICON_H_
