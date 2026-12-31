// Original Songyan implementation; GPL-3.0-only (see repository LICENSE).
// Unified lexicon implementation: InMemoryImeLexicon + Phase 1 RimeTableLexicon.
#include "songyan_ime_lexicon.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <bitset>

#ifdef SONGYAN_IME_WITH_RIME
#include "songyan_ime_lattice.h"
#include "songyan_ime_spelling.h"

#include <filesystem>
#include <fstream>
#include <memory>
#include <unordered_set>

#include <opencc/SimpleConverter.hpp>
#include <rime/algo/syllabifier.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/deployer.h>
#include <rime/dict/dictionary.h>
#include <rime/dict/reverse_lookup_dictionary.h>
#include <rime/dict/table.h>
#include <rime/dict/user_dictionary.h>
#include <rime/schema.h>
#include <rime/service.h>
#include <rime/ticket.h>
#include <utf8.h>
#endif

#ifdef SONGYAN_IME_WITH_SYLM
#include "songyan_lm_rime.h"
#endif

namespace songyan::ime {

namespace {

std::string ToLowerAscii(std::string_view s) {
  std::string out(s.size(), '\0');
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    out[i] = c;
  }
  return out;
}

// Proper negative log-probability fallback for OOV user words not present in the base
// dictionary (anchored to `base_norm`, never returning a positive log-probability > 0).
float ComputeOovUserLogProb(uint32_t commits, uint64_t age_ticks, float base_norm) {
  const float base = -0.45f * base_norm;
  const float freq_boost = std::min(1.50f, 0.35f * std::log1p(static_cast<float>(commits)));
  const float recency_boost = 0.25f * std::exp(-0.02f * static_cast<float>(age_ticks));
  return std::min(-0.50f, base + freq_boost + recency_boost);
}

}  // namespace

std::string InMemoryImeLexicon::PackKey(bool jyutping, const uint16_t* ids, size_t len) {
  std::string key;
  key.resize(1 + len * 2);
  key[0] = jyutping ? 'Y' : 'M';
  for (size_t i = 0; i < len; ++i) {
    key[1 + i * 2] = static_cast<char>(ids[i] & 0xFFu);
    key[2 + i * 2] = static_cast<char>((ids[i] >> 8) & 0xFFu);
  }
  return key;
}

void InMemoryImeLexicon::AddWord(InputMode mode, const std::vector<std::string>& syllables,
                                 std::string text, float log_prob) {
  std::vector<uint16_t> ids;
  ids.reserve(syllables.size());
  for (const auto& s : syllables) {
    const uint16_t id = LookupSyllableId(mode, s);
    if (id == kInvalidSyllableId) return;
    ids.push_back(id);
  }
  AddWordByIds(mode, ids, std::move(text), log_prob);
}

void InMemoryImeLexicon::AddWordByIds(InputMode mode, const std::vector<uint16_t>& ids,
                                      std::string text, float log_prob) {
  if (ids.empty() || text.empty()) return;
  const std::string key = PackKey(IsJyutpingMode(mode), ids.data(), ids.size());
  auto& vec = dict_[key];
  for (auto& existing : vec) {
    if (existing.text == text) {
      if (log_prob > existing.log_prob) existing.log_prob = log_prob;
      std::sort(vec.begin(), vec.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
        return a.log_prob > b.log_prob;
      });
      return;
    }
  }
  vec.push_back({std::move(text), log_prob, false, 0});
  std::sort(vec.begin(), vec.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
    return a.log_prob > b.log_prob;
  });
}

void InMemoryImeLexicon::AddEnglishWord(std::string text, float log_prob) {
  if (text.empty()) return;
  EnItem item;
  item.lower = ToLowerAscii(text);
  item.digits = LettersToT9Digits(item.lower);
  item.text = std::move(text);
  item.log_prob = log_prob;
  const size_t idx = en_words_.size();
  en_words_.push_back(std::move(item));
  const auto& stored = en_words_.back();
  en_by_lower_[stored.lower].push_back(idx);
  if (!stored.digits.empty()) {
    en_by_digits_[stored.digits].push_back(idx);
  }
}

void InMemoryImeLexicon::AddBigram(std::string prev_word, std::string cur_word, float log_prob) {
  std::string key;
  key.reserve(prev_word.size() + 1 + cur_word.size());
  key.append(prev_word);
  key.push_back('\t');
  key.append(cur_word);
  bigrams_[std::move(key)] = log_prob;
}

void InMemoryImeLexicon::SetScriptConverter(std::function<std::string(std::string_view)> fn) {
  script_converter_ = std::move(fn);
}

size_t InMemoryImeLexicon::UserCommitCount(InputMode mode,
                                           const std::vector<std::string>& syllables,
                                           std::string_view text) const {
  std::vector<uint16_t> ids;
  ids.reserve(syllables.size());
  for (const auto& s : syllables) {
    const uint16_t id = LookupSyllableId(mode, s);
    if (id == kInvalidSyllableId) return 0;
    ids.push_back(id);
  }
  const std::string key = PackKey(IsJyutpingMode(mode), ids.data(), ids.size());
  auto it = user_db_.find(key);
  if (it == user_db_.end()) return 0;
  for (const auto& rec : it->second) {
    if (rec.text == text) return rec.commits;
  }
  return 0;
}

void InMemoryImeLexicon::LookupWords(InputMode mode,
                                     const uint16_t* syllable_ids,
                                     size_t len,
                                     size_t max_results,
                                     std::vector<LexiconEntry>& out) const {
  out.clear();
  if (!syllable_ids || len == 0 || max_results == 0) return;
  const std::string key = PackKey(IsJyutpingMode(mode), syllable_ids, len);
  auto it = dict_.find(key);
  if (it == dict_.end()) return;
  const size_t n = std::min(max_results, it->second.size());
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    out.push_back(it->second[i]);
  }
}

void InMemoryImeLexicon::LookupSingleChars(InputMode mode,
                                           uint16_t syllable_id,
                                           size_t offset,
                                           size_t limit,
                                           std::vector<LexiconEntry>& out,
                                           bool& has_more) const {
  out.clear();
  has_more = false;
  const std::string key = PackKey(IsJyutpingMode(mode), &syllable_id, 1);
  auto it = dict_.find(key);
  if (it == dict_.end() || offset >= it->second.size()) return;
  const size_t end = std::min(it->second.size(), offset + limit);
  out.reserve(end - offset);
  for (size_t i = offset; i < end; ++i) {
    out.push_back(it->second[i]);
  }
  has_more = (end < it->second.size());
}

void InMemoryImeLexicon::LookupUserWords(InputMode mode,
                                         const uint16_t* syllable_ids,
                                         size_t len,
                                         size_t max_results,
                                         std::vector<LexiconEntry>& out) const {
  out.clear();
  if (!syllable_ids || len == 0 || max_results == 0) return;
  const std::string key = PackKey(IsJyutpingMode(mode), syllable_ids, len);
  auto it = user_db_.find(key);
  if (it == user_db_.end()) return;
  out.reserve(it->second.size());
  for (const auto& rec : it->second) {
    const uint64_t age = (tick_ >= rec.last_tick) ? (tick_ - rec.last_tick) : 0;
    out.push_back({rec.text, ComputeOovUserLogProb(rec.commits, age, 5.5f), true, rec.commits});
  }
  std::sort(out.begin(), out.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
    return a.log_prob > b.log_prob;
  });
  if (out.size() > max_results) out.resize(max_results);
}

void InMemoryImeLexicon::LookupEnglish(std::string_view key,
                                       bool folded_t9,
                                       bool exact_only,
                                       size_t max_results,
                                       std::vector<EnglishEntry>& out) const {
  out.clear();
  if (key.empty() || max_results == 0) return;
  const std::string norm = folded_t9 ? std::string(key) : ToLowerAscii(key);

  auto append_exact = [&](const std::unordered_map<std::string, std::vector<size_t>>& idx_map) {
    auto it = idx_map.find(norm);
    if (it == idx_map.end()) return;
    for (size_t id : it->second) {
      const auto& w = en_words_[id];
      out.push_back({w.text, w.lower, w.log_prob, true});
    }
  };

  if (folded_t9) {
    append_exact(en_by_digits_);
  } else {
    append_exact(en_by_lower_);
  }

  if (!exact_only && out.size() < max_results && norm.size() >= 2) {
    for (const auto& w : en_words_) {
      const std::string& field = folded_t9 ? w.digits : w.lower;
      if (field.size() > norm.size() && field.compare(0, norm.size(), norm) == 0) {
        out.push_back({w.text, w.lower, w.log_prob - 1.2f, false});
      }
    }
  }

  std::sort(out.begin(), out.end(), [](const EnglishEntry& a, const EnglishEntry& b) {
    if (a.exact_match != b.exact_match) return a.exact_match > b.exact_match;
    return a.log_prob > b.log_prob;
  });
  if (out.size() > max_results) out.resize(max_results);
}

float InMemoryImeLexicon::LookupBigram(std::string_view prev_word,
                                       std::string_view cur_word) const {
  if (prev_word.empty() || cur_word.empty()) return 0.0f;
  std::string key;
  key.reserve(prev_word.size() + 1 + cur_word.size());
  key.append(prev_word);
  key.push_back('\t');
  key.append(cur_word);
  auto it = bigrams_.find(key);
  return (it != bigrams_.end()) ? it->second : 0.0f;
}

void InMemoryImeLexicon::RecordCommit(InputMode mode,
                                      std::string_view text,
                                      const std::vector<uint16_t>& canonical_syllables,
                                      bool privacy_guard) {
  if (privacy_guard || text.empty() || canonical_syllables.empty()) return;
  ++tick_;
  const std::string key =
      PackKey(IsJyutpingMode(mode), canonical_syllables.data(), canonical_syllables.size());
  auto& vec = user_db_[key];
  for (auto& rec : vec) {
    if (rec.text == text) {
      ++rec.commits;
      rec.last_tick = tick_;
      return;
    }
  }
  vec.push_back({std::string(text), 1u, tick_});
}

bool InMemoryImeLexicon::ForgetUserWord(InputMode mode,
                                        std::string_view text,
                                        const std::vector<uint16_t>& canonical_syllables) {
  if (text.empty() || canonical_syllables.empty()) return false;
  const std::string key =
      PackKey(IsJyutpingMode(mode), canonical_syllables.data(), canonical_syllables.size());
  auto it = user_db_.find(key);
  if (it == user_db_.end()) return false;
  auto& vec = it->second;
  const size_t before = vec.size();
  vec.erase(std::remove_if(vec.begin(), vec.end(),
                           [text](const UserRecord& r) { return r.text == text; }),
            vec.end());
  return vec.size() < before;
}

std::string InMemoryImeLexicon::ConvertScript(std::string_view text) const {
  if (script_converter_) return script_converter_(text);
  return std::string(text);
}

#ifdef SONGYAN_IME_WITH_RIME
namespace {

void LearnSelection(rime::UserDictionary& dict, const rime::DictEntry& entry) {
  // Host tests can also link stock librime. Keep its normal learning
  // semantics for any other user dictionary, even under a Songyan schema.
#ifdef RIME_USER_DICTIONARY_HAS_FRESH_LEARNING
  if (dict.name() == "songyan_pinyin") {
    dict.LearnAsNewIfDeleted(entry);
    return;
  }
#endif
  dict.UpdateEntry(entry, /*commits=*/1);
}

size_t CountUtf8CodepointsLocal(std::string_view s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0u) != 0x80u) ++n;
  }
  return n;
}

uint32_t ExtractFuzzyFlagsFromConfig(rime::Config* config) {
  if (!config) return kFuzzyNone;
  auto list = config->GetList("speller/algebra");
  if (!list) return kFuzzyNone;
  uint32_t flags = kFuzzyNone;
  for (size_t i = 0; i < list->size(); ++i) {
    std::string rule;
    if (!list->GetValueAt(i) || !list->GetValueAt(i)->GetString(&rule)) continue;
    if (rule.rfind("fuzz/", 0) != 0) continue;
    if (rule == "fuzz/^zh/z/" || rule == "fuzz/^z(?!h)/zh/") flags |= kFuzzyZhZ;
    else if (rule == "fuzz/^ch/c/" || rule == "fuzz/^c(?!h)/ch/") flags |= kFuzzyChC;
    else if (rule == "fuzz/^sh/s/" || rule == "fuzz/^s(?!h)/sh/") flags |= kFuzzyShS;
    else if (rule == "fuzz/^n/l/" || rule == "fuzz/^l/n/") flags |= kFuzzyNL;
    else if (rule == "fuzz/^r/l/" || rule == "fuzz/^l/r/") flags |= kFuzzyRL;
    else if (rule == "fuzz/^f/h/" || rule == "fuzz/^h/f/") flags |= kFuzzyFH;
    // The combined keyboard preset also covers -ian and -uan. Individual
    // scheme presets for the three finals must remain independently selectable.
    else if (rule == "fuzz/an(?!g)/ang/" || rule == "fuzz/ang/an/") {
      flags |= kFuzzyAnAng | kFuzzyIanIang | kFuzzyUanUang;
    } else if (rule.find("an$/$1ang/") != std::string::npos ||
             rule.find("ang$/$1an/") != std::string::npos) {
      flags |= kFuzzyAnAng;
    } else if (rule == "fuzz/en$/eng/" || rule == "fuzz/eng$/en/" ||
               rule == "fuzz/en(?!g)/eng/" || rule == "fuzz/eng/en/") {
      flags |= kFuzzyEnEng;
    } else if (rule == "fuzz/in$/ing/" || rule == "fuzz/ing$/in/" ||
               rule == "fuzz/in(?!g)/ing/" || rule == "fuzz/ing/in/") {
      flags |= kFuzzyInIng;
    } else if (rule == "fuzz/ian$/iang/" || rule == "fuzz/iang$/ian/") {
      flags |= kFuzzyIanIang;
    } else if (rule == "fuzz/uan$/uang/" || rule == "fuzz/uang$/uan/") {
      flags |= kFuzzyUanUang;
    }
  }
  return flags;
}

uint8_t ExtractAllowedPacksFromConfig(rime::Config* config, uint8_t default_packs) {
  if (!config) return default_packs;
  auto list = config->GetList("songyan_lm/allowed_packs");
  if (!list || list->size() == 0) return default_packs;
  uint8_t mask = kPackNone;
  for (size_t i = 0; i < list->size(); ++i) {
    std::string name;
    if (!list->GetValueAt(i) || !list->GetValueAt(i)->GetString(&name)) continue;
    if (name == "cmn") mask |= kPackCmn;
    else if (name == "yue") mask |= kPackYue;
    else if (name == "en") mask |= kPackEn;
  }
  return (mask != kPackNone) ? mask : default_packs;
}

std::string ResolveOpenccConfigPath(const std::string& filename) {
  if (filename.empty()) return {};
  auto& deployer = rime::Service::instance().deployer();
  namespace fs = std::filesystem;
  const fs::path user_p = fs::path(deployer.user_data_dir) / "opencc" / filename;
  if (fs::exists(user_p)) return user_p.string();
  const fs::path shared_p = fs::path(deployer.shared_data_dir) / "opencc" / filename;
  if (fs::exists(shared_p)) return shared_p.string();
  return {};
}

class RimeTableLexicon final : public IImeLexicon {
 public:
  RimeTableLexicon(rime::Schema* schema,
                   rime::Context* context,
                   InputMode mode,
                   DoublePinyinLayout layout,
                   const std::string& fallback_source_schema_id = {},
                   bool review_only = false)
      : mode_(mode) {
    if (!schema) return;

    // 1. Primary Dictionary (zero-copy mmap tables shared with librime).
    if (auto* dict_comp = rime::Dictionary::Require("dictionary")) {
      rime::Ticket dict_ticket(schema, "translator");
      dict_.reset(dict_comp->Create(dict_ticket));
      if (dict_ && !dict_->Load()) dict_.reset();

      if (!review_only) {
        // Secondary English dictionary (`songyan_en`). T9 companion schemas (`keyboard_<hash>_9`)
        // may omit the `songyan_en:` block, so fall back to the source schema when available.
        rime::Ticket en_ticket(schema, "songyan_en");
        en_dict_.reset(dict_comp->Create(en_ticket));
        if (en_dict_ && !en_dict_->Load()) en_dict_.reset();
        if (!en_dict_ && !fallback_source_schema_id.empty() &&
            fallback_source_schema_id != schema->schema_id()) {
          rime::Schema source_schema(fallback_source_schema_id);
          rime::Ticket src_en_ticket(&source_schema, "songyan_en");
          en_dict_.reset(dict_comp->Create(src_en_ticket));
          if (en_dict_ && !en_dict_->Load()) en_dict_.reset();
        }
      }
    }

    if (!dict_ || !dict_->loaded() || !dict_->primary_table()) return;

    // Voice review reads the active scheme's pronunciations, including Jyutping.
    if (auto* factory = rime::ReverseLookupDictionary::Require("reverse_lookup_dictionary"))
      reverse_.reset(factory->Create(rime::Ticket(schema, "translator")));
    if (!review_only && !IsJyutpingMode(mode_)) {
      const auto& deployer = rime::Service::instance().deployer();
      for (const auto& root : {deployer.user_data_dir, deployer.shared_data_dir}) {
        const auto path = std::filesystem::path(root) / "dicts" / "songyan_spelling.syki";
        auto index = std::make_unique<SpellingIndex>();
        if (index->Open(path.c_str(), mode_, layout)) {
          spelling_ = std::move(index);
          break;
        }
      }
    }

    // 2. Build dense O(1) canonical SyllableId -> rime::SyllableId index & calibrate log-prob norm.
    const size_t count = IsJyutpingMode(mode_) ? kJyutpingSyllableCount : kMandarinSyllableCount;
    our_to_rime_.assign(count, -1);
    empty_user_prefix_.resize(count);
    auto* primary = dict_->primary_table().get();
    float max_w = 6.0f;
    size_t empty_run = 0;
    for (rime::SyllableId rid = 0; rid < 8192; ++rid) {
      std::string syl = primary->GetSyllableById(rid);
      if (syl.empty()) {
        if (++empty_run > 64 && rid > 1024) break;
        continue;
      }
      empty_run = 0;
      const uint16_t our_id = LookupSyllableId(mode_, syl);
      if (our_id != kInvalidSyllableId && our_id < our_to_rime_.size() &&
          our_to_rime_[our_id] < 0) {
        our_to_rime_[our_id] = rid;
        if (review_only) continue;
        rime::TableAccessor acc = primary->QueryWords(rid);
        if (!acc.exhausted()) {
          if (const auto* e = acc.entry()) {
            max_w = std::max(max_w, static_cast<float>(e->weight));
          }
        }
      }
    }
    base_norm_ = max_w + 1.5f;

    if (review_only) {
      InitOpencc(schema->config(), context);
      valid_ = reverse_ != nullptr;
      return;
    }

    // Calibrate English dictionary log-prob baseline.
    if (en_dict_ && en_dict_->loaded() && en_dict_->primary_table()) {
      float en_max = 6.0f;
      auto* en_tbl = en_dict_->primary_table().get();
      for (rime::SyllableId rid = 0; rid < 512; ++rid) {
        std::string s = en_tbl->GetSyllableById(rid);
        if (s.empty()) continue;
        rime::TableAccessor acc = en_tbl->QueryWords(rid);
        if (!acc.exhausted()) {
          if (const auto* e = acc.entry()) {
            en_max = std::max(en_max, static_cast<float>(e->weight));
          }
        }
      }
      en_base_norm_ = en_max + 1.5f;
    }

    // 3. Attach live UserDictionary (shared LevelDB handle via Rime db_pool_).
    if (auto* user_comp = rime::UserDictionary::Require("user_dictionary")) {
      rime::Ticket user_ticket(schema, "translator");
      user_dict_.reset(user_comp->Create(user_ticket));
      if (user_dict_) {
        user_dict_->Attach(dict_->primary_table(), dict_->prism());
        if (!user_dict_->Load()) user_dict_.reset();
      }
    }

    // 4. Attach OpenCC SimpleConverter + emoji map + optional custom_phrase.txt.
    InitOpencc(schema->config(), context);
    InitEmojiMap(schema->config(), context);
    LoadCustomPhrases(schema->config());
    valid_ = true;
  }

  bool IsValid() const { return valid_; }

  void LookupWords(InputMode mode,
                   const uint16_t* syllable_ids,
                   size_t len,
                   size_t max_results,
                   std::vector<LexiconEntry>& out) const override {
    out.clear();
    if (!valid_ || !dict_ || !syllable_ids || len == 0 || max_results == 0) return;
    if (IsJyutpingMode(mode) != IsJyutpingMode(mode_)) return;

    // Delegate single-syllable lookup to the merged frequency-sorted cache so Stage 1
    // Viterbi always sees the true top-frequency characters (O(1), zero table scan).
    if (len == 1) {
      bool ignored_more = false;
      LookupSingleChars(mode, syllable_ids[0], 0, max_results, out, ignored_more);
      return;
    }

    rime::Code code;
    code.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      if (syllable_ids[i] >= our_to_rime_.size()) return;
      const rime::SyllableId rid = our_to_rime_[syllable_ids[i]];
      if (rid < 0) return;
      code.push_back(rid);
    }

    const size_t max_scan = (len > 3) ? kLongPhraseScanLimit : kShortPhraseScanLimit;
    for (const auto& table : dict_->tables()) {
      if (!table || !table->IsOpen()) continue;
      rime::TableAccessor acc = QueryPhrases(table.get(), code);
      size_t scanned = 0;
      size_t taken = 0;
      while (!acc.exhausted() && taken < max_results && scanned < max_scan) {
        ++scanned;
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
          if (!txt.empty() && CountUtf8CodepointsLocal(txt) == len) {
            const float lp = static_cast<float>(e->weight) - base_norm_;
            bool merged = false;
            for (auto& existing : out) {
              if (existing.text == txt) {
                if (lp > existing.log_prob) existing.log_prob = lp;
                merged = true;
                break;
              }
            }
            if (!merged) {
              out.push_back({std::move(txt), lp, false, 0});
              ++taken;
            }
          }
        }
        acc.Next();
      }
    }
    std::sort(out.begin(), out.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
      return a.log_prob > b.log_prob;
    });
    if (out.size() > max_results) out.resize(max_results);
  }

  void LookupSingleChars(InputMode mode,
                         uint16_t syllable_id,
                         size_t offset,
                         size_t limit,
                         std::vector<LexiconEntry>& out,
                         bool& has_more) const override {
    out.clear();
    has_more = false;
    if (!valid_ || !dict_ || IsJyutpingMode(mode) != IsJyutpingMode(mode_)) return;
    if (syllable_id >= our_to_rime_.size()) return;
    const rime::SyllableId rid = our_to_rime_[syllable_id];
    if (rid < 0) return;

    // Cache merged, frequency-sorted single characters per syllable across all tables
    // so Page 1 always surfaces high-frequency modern characters (never unsorted archaic variants).
    auto cit = single_char_cache_.find(syllable_id);
    if (cit == single_char_cache_.end()) {
      std::vector<LexiconEntry> merged;
      std::unordered_map<std::string, size_t> index_by_text;
      for (const auto& table : dict_->tables()) {
        if (!table || !table->IsOpen()) continue;
        rime::TableAccessor acc = table->QueryWords(rid);
        while (!acc.exhausted()) {
          if (const auto* e = acc.entry()) {
            std::string txt = table->GetEntryText(*e);
            if (!txt.empty() && txt.size() <= 4 && CountUtf8CodepointsLocal(txt) == 1) {
              // Mildly demote CJK Extension B+ (4-byte UTF-8) below common BMP characters
              // when weights tie or are near-zero.
              const bool is_rare_plane = (txt.size() >= 4);
              const float lp =
                  static_cast<float>(e->weight) - base_norm_ - (is_rare_plane ? 6.0f : 0.0f);
              auto it = index_by_text.find(txt);
              if (it == index_by_text.end()) {
                index_by_text.emplace(txt, merged.size());
                merged.push_back({std::move(txt), lp, false, 0});
              } else if (lp > merged[it->second].log_prob) {
                merged[it->second].log_prob = lp;
              }
            }
          }
          acc.Next();
        }
      }
      std::sort(merged.begin(), merged.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
        return a.log_prob > b.log_prob;
      });
      cit = single_char_cache_.try_emplace(syllable_id).first;
      auto& page = cit->second;
      page.reserve(merged.size());
      for (const auto& entry : merged) {
        auto& c = page.emplace_back();
        std::memcpy(c.text, entry.text.data(), entry.text.size());
        c.log_prob = entry.log_prob;
      }
    }

    const auto& cached = cit->second;
    if (offset >= cached.size()) return;
    const size_t end = std::min(cached.size(), offset + limit);
    out.reserve(end - offset);
    for (size_t i = offset; i < end; ++i) {
      const auto& c = cached[i];
      out.push_back({std::string(c.text, strnlen(c.text, sizeof(c.text))), c.log_prob, false, 0});
    }
    has_more = (end < cached.size());
  }

  void LookupUserWords(InputMode mode,
                       const uint16_t* syllable_ids,
                       size_t len,
                       size_t max_results,
                       std::vector<LexiconEntry>& out) const override {
    out.clear();
    if (!valid_ || !user_dict_ || !user_dict_->loaded() || !syllable_ids || len == 0 ||
        max_results == 0) {
      return;
    }
    if (IsJyutpingMode(mode) != IsJyutpingMode(mode_)) return;

    // A non-predictive query for a single syllable visits all records
    // starting with that syllable plus a space, including longer phrases.
    // An empty result therefore rules out every continuation until learning.
    const auto first = syllable_ids[0];
    if (first >= empty_user_prefix_.size() || empty_user_prefix_[first]) return;

    // UserDictionary::LookupWords expects space-separated syllables with NO trailing space
    // (it checks key[len] == ' ' against stored "<syl1> <syl2> \t<text>").
    std::string key;
    for (size_t i = 0; i < len; ++i) {
      if (i > 0) key.push_back(' ');
      key.append(SyllableSpelling(mode, syllable_ids[i]));
    }
    if (auto cit = user_lookup_cache_.find(key); cit != user_lookup_cache_.end()) {
      const size_t n = std::min(max_results, cit->second.size());
      out.assign(cit->second.begin(), cit->second.begin() + static_cast<std::ptrdiff_t>(n));
      return;
    }

    const std::string exact_custom_code = key + " ";
    std::vector<LexiconEntry> cached;
    rime::UserDictEntryIterator it;
    user_dict_->LookupWords(&it, key, /*predictive=*/false, 8);
    if (len == 1 && it.exhausted()) {
      empty_user_prefix_[first] = true;
      return;
    }
    while (!it.exhausted() && cached.size() < 8) {
      if (auto e = it.Peek()) {
        if (e->custom_code == exact_custom_code && !e->text.empty() && e->commit_count > 0) {
          const float w =
              ComputeOovUserLogProb(static_cast<uint32_t>(e->commit_count), 0, base_norm_);
          cached.push_back({e->text, w, true, static_cast<uint32_t>(e->commit_count)});
        }
      }
      it.Next();
    }
    std::sort(cached.begin(), cached.end(), [](const LexiconEntry& a, const LexiconEntry& b) {
      return a.log_prob > b.log_prob;
    });
    const size_t n = std::min(max_results, cached.size());
    out.assign(cached.begin(), cached.begin() + static_cast<std::ptrdiff_t>(n));
    if (user_lookup_cache_.size() >= 4096) user_lookup_cache_.clear();
    user_lookup_cache_.emplace(std::move(key), std::move(cached));
  }

  static constexpr size_t kLongPhraseScanLimit = 128;

  // The deployed table indexes the first three syllables. Read its actual
  // tails, including newly imported words, instead of multiplying ambiguous
  // keys through every syllable in a long word.
  std::vector<std::vector<uint16_t>> LookupLongReadings(
      const SyllableLattice& lat, size_t min_length, size_t max_length,
      bool include_user_words) const override {
    std::vector<std::vector<uint16_t>> words;
    constexpr size_t head = rime::Code::kIndexCodeMaxLength;
    constexpr size_t kPrefixLimit = 128;
    constexpr size_t kReadingLimit = 12;
    // One extra ID asks for the tail index instead of three-syllable words.
    rime::Code code;
    code.resize(head + 1);
    std::vector<uint16_t> path(max_length);
    auto exact = [&](const LatticeEdge& e) {
      return e.is_exact && !e.is_fuzzy && !e.is_typo && e.penalty == 0.f &&
             e.syllable_id < our_to_rime_.size();
    };
    size_t budget = kPrefixLimit;
    auto append = [&](size_t length) {
      const auto last = path.begin() + length;
      if (std::none_of(words.begin(), words.end(), [&](const auto& prior) {
            return std::equal(path.begin(), last, prior.begin(), prior.end());
          })) {
        words.emplace_back(path.begin(), last);
        if (words.size() == kReadingLimit) budget = 0;
      }
    };
    auto collect = [&](size_t p) {
      --budget;
      // A phrase learned across several selections need not exist in any
      // table. Match only complete spellings under this three-syllable prefix.
      if (include_user_words && user_dict_ && user_dict_->loaded() && !empty_user_prefix_[path[0]]) {
        std::string prefix;
        for (size_t i = 0; i < head; ++i) {
          prefix.append(SyllableSpelling(mode_, path[i]));
          prefix.push_back(' ');
        }
        rime::UserDictEntryIterator it;
        user_dict_->LookupWords(&it, prefix, /*predictive=*/true, kLongPhraseScanLimit);
        for (; !it.exhausted(); it.Next()) {
          auto entry = it.Peek();
          if (!entry || entry->commit_count <= 0) continue;
          std::string_view tail = entry->custom_code;
          tail.remove_prefix(prefix.size());
          size_t pos = p, length = head;
          while (pos < lat.length && length < max_length && !tail.empty()) {
            auto split = tail.find(' ');
            if (split == std::string_view::npos) break;
            const auto id = LookupMandarinId(tail.substr(0, split));
            const auto& edges = lat.edges[pos];
            auto edge = std::find_if(edges.begin(), edges.end(), [&](const auto& e) {
              return exact(e) && id == e.syllable_id;
            });
            if (edge == edges.end()) break;
            tail.remove_prefix(split + 1);
            path[length++] = id;
            pos = edge->end;
          }
          if (tail.empty() && pos == lat.length && length >= min_length) append(length);
          if (words.size() == kReadingLimit) return;
        }
      }
      for (const auto& table : dict_->tables()) {
        if (!table || !table->IsOpen()) continue;
        auto cursor = table->QueryPhrases(code);
        for (size_t scanned = 0; !cursor.exhausted() && scanned < kLongPhraseScanLimit;
             cursor.Next(), ++scanned) {
          const auto* tail = cursor.extra_code();
          if (!tail || head + tail->size < min_length || head + tail->size > max_length ||
              lat.length - p > tail->size * kMaxSyllableKeys) continue;
          size_t pos = p, j = 0;
          for (; j < tail->size && pos < lat.length; ++j) {
            const auto& edges = lat.edges[pos];
            auto it = std::find_if(edges.begin(), edges.end(), [&](const auto& edge) {
              return exact(edge) && our_to_rime_[edge.syllable_id] == tail->at[j];
            });
            if (it == edges.end()) break;
            path[head + j] = it->syllable_id;
            pos = it->end;
          }
          if (j == tail->size && pos == lat.length) append(head + j);
          if (words.size() == kReadingLimit) return;
        }
      }
    };
    auto visit = [&](auto&& self, size_t p, size_t depth) -> void {
      for (const auto& e : lat.edges[p]) {
        if (!budget || !e.is_exact) return;
        if (!exact(e) || e.end == lat.length || !lat.strict_can_reach_end[e.end] ||
            lat.length - e.end > (max_length - depth - 1) * kMaxSyllableKeys ||
            lat.length - e.end < min_length - depth - 1) continue;
        const auto id = our_to_rime_[e.syllable_id];
        if (id < 0) continue;
        code[depth] = id;
        path[depth] = e.syllable_id;
        if (depth + 1 == head) collect(e.end);
        else self(self, e.end, depth + 1);
      }
    };
    if (valid_ && !IsJyutpingMode(mode_)) visit(visit, 0, 0);
    return words;
  }

  void LookupAbbrevPhrases(InputMode mode,
                            std::string_view raw_code,
                            size_t max_results,
                            bool include_user_words,
                            std::vector<AbbrevPhrase>& words) const override {
    words.clear();
    if (!valid_ || !dict_ || !dict_->prism() || raw_code.empty() || max_results == 0) return;
    if (mode != InputMode::kPinyin26 || IsJyutpingMode(mode_)) return;

    rime::Syllabifier syllabifier("'", /*enable_completion=*/false, /*strict_spelling=*/false);
    rime::SyllableGraph graph;
    syllabifier.BuildSyllableGraph(std::string(raw_code), *dict_->prism(), &graph);
    if (graph.interpreted_length != raw_code.size()) return;

    // An abbreviation is ambiguous even when the text is not. Take the
    // dictionary's matching code instead of reverse-converting the characters.
    auto collect = [&](const auto& lookup, bool personal, std::vector<AbbrevPhrase>& out) {
      if (!lookup) return;
      auto it = lookup->find(raw_code.size());
      if (it == lookup->end()) return;
      auto& entries = it->second;
      std::unordered_set<std::string> seen;
      const size_t limit = personal ? std::min<size_t>(4, max_results) : max_results;
      while (!entries.exhausted() && out.size() < limit) {
        auto entry = entries.Peek();
        entries.Next();
        if (!entry || entry->text.empty() || (personal && entry->commit_count <= 0) ||
            !seen.insert(entry->text).second)
          continue;
        AbbrevPhrase hit;
        hit.text = entry->text;
        hit.is_user_word = personal;
        if (personal) {
          hit.commit_count = static_cast<uint32_t>(entry->commit_count);
          hit.log_prob = ComputeOovUserLogProb(hit.commit_count, 0, base_norm_);
        } else {
          const float raw = static_cast<float>(entry->weight);
          hit.log_prob = raw <= 0.f ? raw : raw - base_norm_;
        }
        hit.syllable_ids.reserve(entry->code.size());
        for (auto id : entry->code) {
          auto ours = LookupMandarinId(dict_->primary_table()->GetSyllableById(id));
          if (ours == kInvalidSyllableId) {
            hit.syllable_ids.clear();
            break;
          }
          hit.syllable_ids.push_back(ours);
        }
        out.push_back(std::move(hit));
      }
    };
    collect(dict_->Lookup(graph, 0, nullptr, /*predict_word=*/false, 0.0), false, words);
    if (!include_user_words || !user_dict_ || !user_dict_->loaded()) return;
    std::vector<AbbrevPhrase> learned;
    collect(user_dict_->Lookup(graph, 0, raw_code.size()), true, learned);
    // Many unrelated phrases share the same initials. A newly learned word
    // without a dictionary prior competes with the tail of the list.
    const size_t known = words.size();
    for (auto& hit : learned) {
      auto end = words.begin() + known;
      auto same = std::find_if(words.begin(), end,
                               [&](const auto& w) { return w.text == hit.text; });
      if (same != end) {
        hit.log_prob = same->log_prob;
        *same = std::move(hit);
      } else {
        if (known) hit.log_prob = words[known - 1].log_prob;
        words.push_back(std::move(hit));
      }
    }
  }

  void LookupEnglish(std::string_view key,
                     bool folded_t9,
                     bool exact_only,
                     size_t max_results,
                     std::vector<EnglishEntry>& out) const override {
    out.clear();
    if (!en_dict_ || !en_dict_->loaded() || key.empty() || max_results == 0) return;

    // A two-key abbreviation has at most sixteen spellings. Query just
    // those rows rather than building the full English index one key early.
    if (folded_t9 && key.size() == 2) {
      auto* prism = en_dict_->prism().get();
      auto* table = en_dict_->primary_table().get();
      if (!prism || !table || !IsT9Digit(key[0]) || !IsT9Digit(key[1])) return;
      auto collect = [&](const std::string& spelling) {
        int id = -1;
        if (!prism->GetValue(spelling, &id) || id < 0) return false;
        for (auto it = prism->QuerySpelling(id); !it.exhausted(); it.Next()) {
          const auto rid = it.syllable_id();
          const auto code = ToLowerAscii(table->GetSyllableById(rid));
          if (code.size() != 2 || LettersToT9Digits(code) != key) continue;
          auto row = table->QueryWords(rid);
          if (row.exhausted() || !row.entry()) continue;
          const auto weight = static_cast<float>(row.entry()->weight) - en_base_norm_;
          out.push_back({table->GetEntryText(*row.entry()), code, weight, true});
        }
        return true;
      };
      // A keyboard adapter has a digit prism. A plain source schema has letters.
      if (!collect(std::string(key))) {
        static constexpr std::string_view starts = "adgjmptw{";
        const auto i = key[0] - '2', j = key[1] - '2';
        for (char a = starts[i]; a < starts[i + 1]; ++a)
          for (char b = starts[j]; b < starts[j + 1]; ++b) collect(std::string{a, b});
      }
      std::stable_sort(out.begin(), out.end(),
                       [](const auto& a, const auto& b) { return a.log_prob > b.log_prob; });
      if (out.size() > max_results) out.resize(max_results);
      return;
    }

    if (folded_t9) {
      const auto digits = FoldedCode(key);
      if (!digits) return;
      EnsureEnT9Index(key.front());
      const auto& index = en_t9_index_[key.front() - '2'];
      auto it = std::lower_bound(index.begin(), index.end(), digits,
                                 [](const auto& e, uint64_t d) { return e.digits < d; });
      auto* table = en_dict_->primary_table().get();
      for (; it != index.end() && it->digits == digits; ++it) {
        auto entry = table->QueryWords(it->rid);
        out.push_back({table->GetEntryText(*entry.entry()), table->GetSyllableById(it->rid),
                       it->log_prob, true});
        if (out.size() >= 2 || out.size() >= max_results) break;
      }
      return;
    }

    bool has_upper = false;
    for (char c : key) {
      if (c >= 'A' && c <= 'Z') {
        has_upper = true;
        break;
      }
    }
    if (has_upper) {
      en_lower_buf_.resize(key.size());
      for (size_t i = 0; i < key.size(); ++i) {
        char c = key[i];
        en_lower_buf_[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
      }
    } else {
      en_lower_buf_.assign(key.data(), key.size());
    }
    // O(len) zero-allocation Prism double-array fast-reject for exact CSW span checks.
    if (exact_only && en_dict_->prism()) {
      int prism_val = -1;
      if (!en_dict_->prism()->GetValue(en_lower_buf_, &prism_val) || prism_val < 0) return;
    }
    rime::DictEntryIterator dit;
    en_dict_->LookupWords(&dit, en_lower_buf_, /*predictive=*/!exact_only, max_results * 4);
    std::unordered_set<std::string> seen;
    while (!dit.exhausted() && out.size() < max_results * 2) {
      if (auto e = dit.Peek()) {
        if (!e->text.empty() && seen.insert(e->text).second) {
          const std::string elow = ToLowerAscii(e->text);
          const bool exact = (elow == en_lower_buf_);
          if (!exact_only || exact) {
            // `Dictionary::LookupWords` returns normalized negative log-probabilities
            // (`log(freq / total)` ~ -6..-14), whereas `Table::QueryWords` returns positive
            // `log(count)` calibrated against `en_base_norm_`. Align both onto the CJK
            // log-prob scale without double-subtracting `en_base_norm_`.
            const float raw_w = static_cast<float>(e->weight);
            const float norm_lp = (raw_w <= 0.0f) ? (raw_w + 3.5f) : (raw_w - en_base_norm_);
            const float lp = norm_lp - (exact ? 0.0f : 1.2f);
            out.push_back({e->text, elow, lp, exact});
          }
        }
      }
      dit.Next();
    }
    std::sort(out.begin(), out.end(), [](const EnglishEntry& a, const EnglishEntry& b) {
      if (a.exact_match != b.exact_match) return a.exact_match > b.exact_match;
      return a.log_prob > b.log_prob;
    });
    if (out.size() > max_results) out.resize(max_results);
  }

  std::vector<VoiceChoice> VoiceChoices(std::string_view text, int32_t start, int32_t end,
                                        int32_t limit) override {
    // Only a short window around a tap should cross the host boundary.
    if (!reverse_ || text.size() > 512 || !utf8::is_valid(text.begin(), text.end()) ||
        !reverse_->Load())
      return {};
    struct Letter {
      size_t byte;
      int32_t unit;
      std::vector<rime::SyllableId> readings;
    };
    std::vector<Letter> letters;
    int32_t unit = 0;
    size_t first = 0, last = 0;
    for (auto p = text.begin(); p != text.end();) {
      if (unit == start) first = letters.size();
      if (unit < end) last = letters.size() + 1;
      letters.push_back({size_t(p - text.begin()), unit, {}});
      unit += utf8::unchecked::next(p) > 0xffff ? 2 : 1;
    }
    letters.push_back({text.size(), unit, {}});
    if (letters[first].unit != start || letters[last].unit != end || last - first > 24) return {};
    auto slice = [&](size_t l, size_t r) {
      return text.substr(letters[l].byte, letters[r].byte - letters[l].byte);
    };
    constexpr size_t kMaxPhrase = 12;
    const size_t lower = first < kMaxPhrase ? 0 : first - kMaxPhrase + 1;
    const size_t upper = std::min(letters.size() - 1, last + kMaxPhrase - 1);
    for (size_t i = lower; i < upper; ++i) {
      auto word = slice(i, i + 1);
      if (SpellingIndex::IsHanWord(word, 1)) letters[i].readings = VoiceReadings(word);
    }
    struct Option {
      size_t from, to, length;
      std::string replacement;
      float score;
      std::string focused;
      std::string label;
      // A neighbouring word may share only one character with a tapped word.
      // Keep the change if another phrase also supports it inside the tap.
      bool edge_only;
    };
    [[maybe_unused]] bool whole_word = false;
    std::vector<Option> options;
    auto offer = [&](size_t at, size_t count, std::string_view word, float prior) {
      // Compare the displayed forms so a tap doesn't rewrite the surrounding script.
      std::string converted;
      if (opencc_) {
        converted = ConvertScript(word);
        if (!SpellingIndex::IsHanWord(converted, count)) return;
        word = converted;
      }
      // Different dictionary phrases can describe the same change. Keep the
      // smallest changed span so surrounding edits stay independently undoable.
      size_t from = at + count, to = at;
      auto p = word.begin(), left = p, right = p;
      int edits = 0;
      bool hit = false;
      std::string focused(slice(first, std::max(first, at)));
      for (size_t i = at; i < at + count; ++i) {
        auto before = p;
        utf8::unchecked::next(p);
        if (first <= i && i < last) focused.append(before, p);
        if (slice(i, i + 1) == std::string_view(before, size_t(p - before))) continue;
        if (++edits > (count >= 4 ? 2 : 1)) return;
        if (edits == 1) {
          from = i;
          left = before;
        }
        hit |= first <= i && i < last;
        to = i + 1;
        right = p;
      }
      if (!edits && at == first && at + count == last) whole_word = true;
      if (!hit) return;
      focused.append(slice(std::min(last, at + count), last));
      const float score = prior + 2.f * (float(count) - 2.f) - 2.f * (edits - 1);
      // A character-sized chip can split a name. Show the name, but commit
      // only the changed character so the preceding chip remains editable.
      const bool show_word = count > 1 && count <= 6 && first + 1 == last &&
                             from == first && to == last;
      Option proposal{from, to, count, std::string(left, right), score, std::move(focused),
                      show_word ? std::string(word) : std::string{},
                      last > first + 1 && (at + count <= first + 1 || at + 1 >= last)};
      for (auto& old : options) {
        if (old.focused != proposal.focused) continue;
        // Do not change a neighbouring pronoun when a local edit fixes the same word.
        const bool local = first <= from && to <= last;
        const bool old_local = first <= old.from && old.to <= last;
        if (local != old_local ? local : score > old.score) std::swap(old, proposal);
        old.edge_only &= proposal.edge_only;
        // A longer phrase can provide useful evidence while adding an unrelated
        // prefix to the button. Prefer its shorter, independently attested suffix.
        const size_t n = proposal.label.size();
        if (n && old.from == proposal.from && old.to == proposal.to &&
            (old.label.empty() || (n < old.label.size() &&
                                   old.label.compare(old.label.size() - n, n, proposal.label) == 0)))
          old.label = std::move(proposal.label);
        return;
      }
      options.push_back(std::move(proposal));
    };
    // The deployed Rime table, including the user's current hotword pack, is
    // authoritative for dictation. For long phrases it indexes the first three
    // syllables, so compare the rest in place instead of expanding every reading.
    for (const auto& table : dict_->tables()) {
      if (!table || !table->IsOpen()) continue;
      for (size_t at = lower; at < last; ++at) {
        rime::Code code;
        auto collect = [&](size_t count, float penalty, bool tail) {
          auto cursor = table->QueryPhrases(code);
          const size_t limit = tail ? 128 : kShortPhraseScanLimit;
          for (size_t scanned = 0; !cursor.exhausted() && scanned < limit; cursor.Next(), ++scanned) {
            size_t length = count;
            float cost = penalty;
            if (tail) {
              const auto* extra = cursor.extra_code();
              if (!extra || extra->size > kMaxPhrase - count) continue;
              length += extra->size;
              if (at + length <= first || at + length > upper) continue;
              bool match = true;
              for (size_t j = 0; j < extra->size; ++j) {
                const auto& values = letters[at + count + j].readings;
                auto it = std::find(values.begin(), values.end(), extra->at[j]);
                if (it == values.end()) {
                  match = false;
                  break;
                }
                cost += .9f * std::min<size_t>(2, it - values.begin());
              }
              if (!match) continue;
            }
            const auto* entry = cursor.entry();
            if (!entry) continue;
            auto word = table->GetEntryText(*entry);
            if (SpellingIndex::IsHanWord(word, length))
              offer(at, length, word, float(entry->weight) / 1.35f + .35f * length - cost);
          }
        };
        auto visit = [&](auto&& self, size_t i, float penalty) -> void {
          if (i == upper) return;
          const auto& readings = letters[i].readings;
          for (size_t k = 0; k < readings.size(); ++k) {
            code.push_back(readings[k]);
            const float cost = penalty + .9f * std::min<size_t>(2, k);
            if (i >= first && code.size() >= 2) collect(code.size(), cost, false);
            if (code.size() < rime::Code::kIndexCodeMaxLength) {
              self(self, i + 1, cost);
            } else if (i + 1 < upper) {
              // The fourth element selects the full tail list for this prefix.
              code.push_back(0);
              collect(rime::Code::kIndexCodeMaxLength, cost, true);
              code.pop_back();
            }
            code.pop_back();
          }
        };
        visit(visit, at, 0.f);
      }
    }
    // A single-character tap can also target an isolated homophone.
    if (options.empty() && last == first + 1) {
      const auto& readings = letters[first].readings;
      for (size_t k = 0; k < readings.size(); ++k) {
        auto words = dict_->primary_table()->QueryWords(readings[k]);
        for (size_t n = 0; !words.exhausted() && n < 12; words.Next(), ++n) {
          const auto* entry = words.entry();
          if (!entry) continue;
          auto word = dict_->primary_table()->GetEntryText(*entry);
          if (SpellingIndex::IsHanWord(word, 1))
            offer(first, 1, word, float(entry->weight) / 1.35f - .9f * std::min<size_t>(2, k));
        }
      }
    }
    auto higher = [](const auto& a, const auto& b) { return a.score > b.score; };
    std::stable_sort(options.begin(), options.end(), higher);
    if (options.size() > 8) options.resize(8);
#ifdef SONGYAN_IME_WITH_SYLM
    // Compare identical amounts of context, including the following characters.
    // Never reuse the incremental cache that belongs to the editing cursor.
    const bool compare_original = whole_word && std::any_of(
        options.begin(), options.end(), [](const auto& option) { return option.edge_only; });
    if (options.size() >= 2 || compare_original) {
      std::unique_ptr<sylm_session_t, decltype(&sylm_session_free)> session(
          sylm_rime_create_review_session(), sylm_session_free);
      if (session) {
        size_t l = first, r = last;
        for (const auto& option : options) {
          l = std::min(l, option.from);
          r = std::max(r, option.to);
        }
        r = std::min(letters.size() - 1, r + 6);
        auto left = slice(l > 24 ? l - 24 : 0, l);
        std::array<std::string, 9> phrases;
        std::array<const char*, 9> pointers;
        std::array<float, 9> scores;
        for (size_t i = 0; i < options.size(); ++i) {
          const auto& option = options[i];
          phrases[i] = std::string(slice(l, option.from)) + option.replacement;
          phrases[i].append(slice(option.to, r));
          pointers[i] = phrases[i].c_str();
        }
        size_t size = options.size();
        if (compare_original) {
          phrases[size] = slice(l, r);
          pointers[size] = phrases[size].c_str();
          ++size;
        }
        if (sylm_session_set_context(session.get(), left.data(), left.size()) >= 0 &&
            sylm_score_candidates(session.get(), pointers.data(), size, scores.data(), 0) == 0 &&
            std::all_of(scores.begin(), scores.begin() + size,
                        [](float value) { return std::isfinite(value); })) {
          // Keep names and new words even when the typing model has never
          // seen them. Only veto weak fragments of a known multi-character word.
          constexpr float kEdgeGap = 5.5f;
          size_t kept = 0;
          for (size_t i = 0; i < options.size(); ++i) {
            auto& option = options[i];
            if (compare_original && option.edge_only &&
                scores[options.size()] - scores[i] > kEdgeGap)
              continue;
            // Reward longer matches, including recent hotwords.
            option.score = scores[i] + 2.f * float(option.length);
            if (kept != i) options[kept] = std::move(option);
            ++kept;
          }
          options.resize(kept);
          std::stable_sort(options.begin(), options.end(), higher);
        }
      }
    }
#endif
    std::vector<VoiceChoice> result;
    for (const auto& option : options) {
      result.push_back(
          {letters[option.from].unit, letters[option.to].unit, option.replacement, option.label});
      if (result.size() == size_t(limit)) break;
    }
    return result;
  }

  std::vector<SentenceAlternative> SentenceAlternatives(
      std::string_view raw, const std::string& text, const std::vector<uint16_t>& ids,
      const std::vector<float>& scores, const ImeGeneration& generation) const override {
#ifdef SONGYAN_IME_WITH_SYLM
    // The mapped grammar belongs to the current scheme, not to this lexicon.
    auto* model = sylm_rime_current_grammar();
    if (spelling_ && model) {
      return spelling_->SentenceAlternatives(raw, text, ids, scores, generation,
                                     [model](const std::string& left, const std::string& word) {
                                       return sygr_query(model, left.c_str(), word.c_str(), 0);
                                     });
    }
#endif
    return {};
  }

  std::vector<SpellingMatch> LookupSpellings(std::string_view raw, const std::string& left,
                                             const ImeGeneration& generation,
                                             SpellingSearch search,
                                             const SyllableLattice* fuzzy) const override {
    if (!spelling_) return {};
    if (search == SpellingSearch::kKeypadTerm)
      return spelling_->Match(raw, generation, {}, false, nullptr, search);
    if (search == SpellingSearch::kWord) return spelling_->Match(raw, generation);
    // A schema change can replace the mapped grammar after this lexicon is bound.
#ifdef SONGYAN_IME_WITH_SYLM
    if (auto* grammar = sylm_rime_current_grammar()) {
      // Several segmentations share the last three characters and the same next word, and the
      // next key asks for nearly all of them again.
      if (!tail_scores_) tail_scores_ = std::make_unique<TailScores>();
      auto& memo = *tail_scores_;
      if (const auto serial = sygr_model_serial(grammar); memo.grammar != serial || memo.left != left) {
        memo.table.fill({});
        memo.grammar = serial;
        memo.left = left;
      }
      auto score_tail = [grammar, &left, &table = memo.table](const std::string& text, size_t offset) {
        // The bundled character grammar and its typo spans use at most four
        // code points. A Han-only prefix needs just three for the next word.
        size_t start = offset;
        unsigned history = 0;
        while (start && history < 3) {
          --start;
          if ((static_cast<unsigned char>(text[start]) & 0xc0) != 0x80) ++history;
        }
        const auto key = std::string_view(text).substr(start);
        const auto split = offset - start;
        const auto slot = std::hash<std::string_view>{}(key) % std::size(table);
        auto& entry = table[slot];
        if (entry.used == key.size() && entry.split == split &&
            !std::memcmp(entry.text, key.data(), key.size()))
          return entry.score;
        const auto prefix = text.substr(start, split);
        const char* tail = text.c_str() + offset;
        // Cancel the grammar's boundary penalty once per call. An incomplete
        // history still needs both clause-initial and left-context scores.
        const double fresh = sygr_query(grammar, prefix.c_str(), tail, 0);
        double score = fresh + 4.0;
        if (!left.empty() && history < 3) {
          const double continued = sygr_query(grammar, (left + prefix).c_str(), tail, 0);
          score = fresh + .8 * (continued - fresh) + 4.0;
        }
        if (key.size() <= sizeof(entry.text)) {
          entry.used = static_cast<uint8_t>(key.size());
          entry.split = static_cast<uint8_t>(split);
          std::memcpy(entry.text, key.data(), key.size());
          entry.score = score;
        }
        return score;
      };
#ifdef __ANDROID__
      auto prepare = [grammar, &left](const char* const* words, size_t count) {
        sygr_prefetch_prefix(grammar, left.c_str(), words, count);
      };
#else
      constexpr auto prepare = nullptr;
#endif
      return spelling_->Match(raw, generation, {}, false, prepare, search, score_tail, fuzzy);
    }
#endif
    if (fuzzy || search == SpellingSearch::kInitials) return {};
    return spelling_->Match(raw, generation, {}, false, nullptr, search);
  }

  void RecordCommit(InputMode mode,
                    std::string_view text,
                    const std::vector<uint16_t>& canonical_syllables,
                    bool privacy_guard) override {
    if (privacy_guard || !valid_ || !user_dict_ || !user_dict_->loaded() || text.empty() ||
        canonical_syllables.empty()) {
      return;
    }
    if (IsJyutpingMode(mode) != IsJyutpingMode(mode_)) return;

    rime::DictEntry entry;
    entry.text.assign(text);
    entry.code.reserve(canonical_syllables.size());
    for (uint16_t sid : canonical_syllables) {
      if (sid >= our_to_rime_.size() || our_to_rime_[sid] < 0) return;
      entry.code.push_back(our_to_rime_[sid]);
      entry.custom_code.append(SyllableSpelling(mode, sid));
      entry.custom_code.push_back(' ');
    }
    LearnSelection(*user_dict_, entry);
    user_lookup_cache_.clear();
    std::fill(empty_user_prefix_.begin(), empty_user_prefix_.end(), false);
  }

  bool ForgetUserWord(InputMode mode,
                      std::string_view text,
                      const std::vector<uint16_t>& canonical_syllables) override {
    if (!valid_ || !user_dict_ || !user_dict_->loaded() || text.empty() ||
        canonical_syllables.empty()) {
      return false;
    }
    if (IsJyutpingMode(mode) != IsJyutpingMode(mode_)) return false;
    rime::DictEntry entry;
    entry.text.assign(text);
    entry.code.reserve(canonical_syllables.size());
    for (uint16_t sid : canonical_syllables) {
      if (sid >= our_to_rime_.size() || our_to_rime_[sid] < 0) return false;
      entry.code.push_back(our_to_rime_[sid]);
      entry.custom_code.append(SyllableSpelling(mode, sid));
      entry.custom_code.push_back(' ');
    }
    // Rime also writes a deletion marker for a missing entry. Check the
    // exact reading and text, including entries outside the candidate cache.
    rime::UserDictEntryIterator it;
    user_dict_->LookupWords(&it, entry.custom_code.substr(0, entry.custom_code.size() - 1),
                            /*predictive=*/false);
    while (!it.exhausted()) {
      auto found = it.Peek();
      if (found && found->commit_count > 0 && found->custom_code == entry.custom_code &&
          found->text == entry.text) {
        break;
      }
      it.Next();
    }
    if (it.exhausted()) return false;
    const bool ok = user_dict_->UpdateEntry(entry, /*commits=*/-1);
    user_lookup_cache_.clear();
    std::fill(empty_user_prefix_.begin(), empty_user_prefix_.end(), false);
    return ok;
  }

  void LookupEmoji(std::string_view text,
                   size_t max_results,
                   std::vector<std::string>& out) const override {
    out.clear();
    if (!emoji_enabled_ || emoji_map_.empty() || text.empty() || max_results == 0) return;
    auto it = emoji_map_.find(std::string(text));
    if (it == emoji_map_.end()) return;
    const size_t n = std::min(max_results, it->second.size());
    out.assign(it->second.begin(), it->second.begin() + static_cast<std::ptrdiff_t>(n));
  }

  void LookupCustomPhrases(std::string_view raw_code,
                           size_t max_results,
                           std::vector<LexiconEntry>& out) const override {
    out.clear();
    if (custom_phrases_.empty() || raw_code.empty() || max_results == 0) return;
    auto it = custom_phrases_.find(std::string(raw_code));
    if (it == custom_phrases_.end()) return;
    const size_t n = std::min(max_results, it->second.size());
    out.assign(it->second.begin(), it->second.begin() + static_cast<std::ptrdiff_t>(n));
  }

  void RefreshSessionOptions(uintptr_t rime_session_id) override {
    auto session = rime::Service::instance().GetSession(rime_session_id);
    if (!session || !session->schema()) return;
    opencc_.reset();
    InitOpencc(session->schema()->config(), session->context());
    InitEmojiMap(session->schema()->config(), session->context());
  }

  bool HasEnglishDict() const { return en_dict_ && en_dict_->loaded(); }

  // The beam converts the same few words again for every path and every key.
  std::string ConvertScript(std::string_view text) const override {
    if (!opencc_ || text.empty()) return std::string(text);
    std::string source(text);
    if (auto it = script_cache_.find(source); it != script_cache_.end()) return it->second;
    try {
      std::string converted = opencc_->Convert(source);
      if (script_cache_.size() >= kScriptCacheLimit) script_cache_.clear();
      return script_cache_.emplace(std::move(source), std::move(converted)).first->second;
    } catch (...) {
      return source;
    }
  }

 private:
  // `used` is zero in an empty slot: a word always has at least one byte.
  struct TailScore {
    char text[24];
    uint8_t used;
    uint8_t split;
    double score;
  };
  struct TailScores {
    uint64_t grammar = 0;
    std::string left;
    std::array<TailScore, 1024> table{};
  };
  static constexpr size_t kScriptCacheLimit = 1024;
  static constexpr size_t kIndexLevels = 3;  // rime::Code::kIndexCodeMaxLength

  // One table's position on the way down to the last phrase looked up.
  struct PhraseCursor {
    rime::table::Index* index = nullptr;
    std::unique_ptr<rime::TableQuery> query;
    std::array<rime::SyllableId, kIndexLevels> path{};
    size_t depth = 0;  // Can exceed the query's level: the rest of `path` leads nowhere.
  };

  // rime::Table::QueryPhrases walks from the root every time, while nearly all of the keypad's
  // chains share their first syllables with the chain before them.
  rime::TableAccessor QueryPhrases(rime::Table* table, const rime::Code& code) const {
    struct Access : rime::Table {
      static rime::table::Index* Index(rime::Table* table) { return table->*(&Access::index_); }
    };
    auto* index = Access::Index(table);
    auto& cursor = phrase_cursors_[table];
    if (!cursor.query || cursor.index != index) {
      cursor.index = index;
      cursor.query = std::make_unique<rime::TableQuery>(index);
      cursor.depth = 0;
    }
    const size_t depth = std::min(code.size() - 1, kIndexLevels);
    size_t shared = 0;
    while (shared < cursor.depth && shared < depth && cursor.path[shared] == code[shared]) ++shared;
    while (cursor.query->level() > shared) cursor.query->Backdate();
    for (cursor.depth = shared; cursor.depth < depth; ++cursor.depth) {
      const auto syllable = code[cursor.depth];
      if (cursor.query->level() == cursor.depth) cursor.query->Advance(syllable);
      cursor.path[cursor.depth] = syllable;
    }
    if (cursor.query->level() != depth) return {};
    return cursor.query->Access(depth == kIndexLevels ? -1 : code[depth]);
  }

  std::vector<rime::SyllableId> VoiceReadings(std::string_view glyph) const {
    std::string word(glyph), codes;
    if (!reverse_->ReverseLookup(word, &codes)) return {};
    std::vector<rime::SyllableId> ids;
    for (size_t i = 0; i < codes.size();) {
      auto end = codes.find(' ', i);
      auto id = LookupSyllableId(mode_, std::string_view(codes).substr(i, end - i));
      if (id < our_to_rime_.size() && our_to_rime_[id] >= 0) ids.push_back(our_to_rime_[id]);
      if (end == codes.npos) break;
      i = end + 1;
    }
    // Rime reverse lookup is unordered. Only polyphones need a frequency lookup.
    if (ids.size() > 1) {
      auto* table = dict_->primary_table().get();
      std::vector<std::pair<float, rime::SyllableId>> ranked;
      for (auto id : ids) {
        auto it = table->QueryWords(id);
        for (; !it.exhausted(); it.Next()) {
          auto* entry = it.entry();
          if (entry && table->GetEntryText(*entry) == word) {
            ranked.emplace_back(float(entry->weight), id);
            break;
          }
        }
      }
      std::sort(ranked.rbegin(), ranked.rend());
      ids.clear();
      for (const auto& item : ranked) ids.push_back(item.second);
    }
    return ids;
  }

  // A single scalar fits in four UTF-8 bytes. Only materialize strings for
  // the visible page, not every homophone seen throughout a typing session.
  struct CachedCharacter {
    char text[4]{};
    float log_prob;
  };

  // Keep a row number into Rime's mapped table instead of copying two
  // strings and allocating a separate vector for every English digit run.
  struct EnT9Item {
    uint64_t digits;
    uint32_t rid;
    float log_prob;
  };

  static uint64_t FoldedCode(std::string_view key) {
    if (key.size() < 3 || key.size() > 14) return 0;
    uint64_t digits = 0;
    for (char c : key) {
      if (!IsT9Digit(c)) return 0;
      digits = (digits << 4) | (c - '0');
    }
    return digits;
  }

  void InitOpencc(rime::Config* config, rime::Context* context) {
    script_cache_.clear();
    if (!context) return;
    std::string cfg_name;
    if (IsJyutpingMode(mode_)) {
      if (context->get_option("simplification")) {
        cfg_name = "hk2s.json";
        if (config) config->GetString("simplification/opencc_config", &cfg_name);
      }
    } else {
      if (context->get_option("zht")) {
        cfg_name = "s2t.json";
        if (config) config->GetString("zht/opencc_config", &cfg_name);
      } else if (context->get_option("zh_tw")) {
        cfg_name = "s2twp.json";
        if (config) config->GetString("zh_tw/opencc_config", &cfg_name);
      } else if (context->get_option("zh_hk")) {
        cfg_name = "s2hk.json";
        if (config) config->GetString("zh_hk/opencc_config", &cfg_name);
      }
    }
    if (cfg_name.empty()) return;
    const std::string resolved = ResolveOpenccConfigPath(cfg_name);
    if (resolved.empty()) return;
    try {
      opencc_ = std::make_unique<opencc::SimpleConverter>(resolved);
    } catch (...) {
      opencc_.reset();
    }
  }

  void InitEmojiMap(rime::Config* config, rime::Context* context) {
    emoji_enabled_ = context ? context->get_option("emoji") : false;
    if (!emoji_enabled_ || !emoji_map_.empty()) return;
    std::string cfg_name = "songyan_emoji.json";
    if (config) config->GetString("emoji/opencc_config", &cfg_name);
    // Load the paired TSV (`songyan_emoji.txt`) directly so multi-emoji mappings expand cleanly.
    std::string txt_name = cfg_name;
    const size_t dot = txt_name.rfind(".json");
    if (dot != std::string::npos) txt_name.replace(dot, 5, ".txt");
    const std::string resolved = ResolveOpenccConfigPath(txt_name);
    if (resolved.empty()) return;
    std::ifstream in(resolved);
    if (!in.is_open()) return;
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      const size_t tab = line.find('\t');
      if (tab == std::string::npos || tab == 0) continue;
      std::string key = line.substr(0, tab);
      std::string vals = line.substr(tab + 1);
      auto& vec = emoji_map_[key];
      size_t p = 0;
      while (p < vals.size()) {
        while (p < vals.size() && vals[p] == ' ') ++p;
        const size_t s = p;
        while (p < vals.size() && vals[p] != ' ') ++p;
        if (p > s) {
          std::string tok = vals.substr(s, p - s);
          if (tok != key) vec.push_back(std::move(tok));
        }
      }
    }
  }

  void LoadCustomPhrases(rime::Config* config) {
    std::string filename = "custom_phrase.txt";
    if (config) {
      std::string user_dict;
      if (config->GetString("custom_phrase/user_dict", &user_dict) && !user_dict.empty()) {
        filename = user_dict;
        if (filename.find('.') == std::string::npos) filename.append(".txt");
      }
    }
    auto& deployer = rime::Service::instance().deployer();
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = {
        fs::path(deployer.user_data_dir) / filename,
        fs::path(deployer.shared_data_dir) / filename,
    };
    for (const auto& path : candidates) {
      if (!fs::exists(path)) continue;
      std::ifstream in(path);
      if (!in.is_open()) continue;
      std::string line;
      while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos || t1 == 0) continue;
        const size_t t2 = line.find('\t', t1 + 1);
        std::string text = line.substr(0, t1);
        std::string code = (t2 == std::string::npos) ? line.substr(t1 + 1)
                                                     : line.substr(t1 + 1, t2 - t1 - 1);
        float weight = 0.0f;
        if (t2 != std::string::npos) {
          try {
            weight = std::log1p(std::max(0.0f, std::stof(line.substr(t2 + 1))));
          } catch (...) {
            weight = 0.0f;
          }
        }
        if (code.empty() || text.empty()) continue;
        auto& vec = custom_phrases_[std::move(code)];
        vec.push_back({std::move(text), -1.0f + 0.1f * weight, true, 1});
      }
      break;
    }
  }

  void EnsureEnT9Index(char first) const {
    auto& loaded = en_t9_built_[first - '2'];
    if (loaded || !en_dict_->primary_table()) return;
    loaded = true;
    auto* tbl = en_dict_->primary_table().get();
    auto& index = en_t9_index_[first - '2'];
    // The Rime syllabary is written in std::set order. Materialize only
    // the letter ranges matching the leading digit, never the whole table
    // on the first three-key combination.
    const auto count = std::min<uint32_t>(tbl->metadata()->num_syllables, 120000);
    auto lower_bound = [&](char letter) {
      uint32_t lo = 0, hi = count;
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        const auto code = tbl->GetSyllableById(mid);
        if (code.empty() || static_cast<unsigned char>(code.front()) < letter)
          lo = mid + 1;
        else
          hi = mid;
      }
      return lo;
    };
    auto collect = [&](uint32_t from, uint32_t to) {
      for (auto rid = from; rid < to; ++rid) {
        rime::TableAccessor acc = tbl->QueryWords(rid);
        if (acc.exhausted()) continue;
        const auto* e = acc.entry();
        if (!e) continue;
        const float lp = static_cast<float>(e->weight) - en_base_norm_;
        if (lp < -6.8f) continue;
        std::string syl = tbl->GetSyllableById(rid);
        if (syl.size() < 3 || syl.size() > 14) continue;
        const std::string digits = LettersToT9Digits(syl);
        if (digits.size() != syl.size()) continue;
        if (tbl->GetEntryText(*e).empty()) continue;
        index.push_back({FoldedCode(digits), rid, lp});
      }
    };
    // A half-open interval for each group of letters on keys 2 through 9.
    static constexpr std::string_view limits = "adgjmptw{";
    const char a = limits[first - '2'], b = limits[first - '2' + 1];
    collect(lower_bound(a - 'a' + 'A'), lower_bound(b - 'a' + 'A'));
    collect(lower_bound(a), lower_bound(b));
    // Preserve dictionary order when two spellings have equal weight.
    std::stable_sort(index.begin(), index.end(), [](const auto& x, const auto& y) {
      if (x.digits != y.digits) return x.digits < y.digits;
      return x.log_prob > y.log_prob;
    });
  }

  InputMode mode_ = InputMode::kPinyin26;
  std::unique_ptr<SpellingIndex> spelling_;
  std::unique_ptr<rime::ReverseLookupDictionary> reverse_;
  std::unique_ptr<rime::Dictionary> dict_;
  std::unique_ptr<rime::Dictionary> en_dict_;
  std::unique_ptr<rime::UserDictionary> user_dict_;
  std::unique_ptr<opencc::SimpleConverter> opencc_;
  bool emoji_enabled_ = false;
  std::unordered_map<std::string, std::vector<std::string>> emoji_map_;
  std::unordered_map<std::string, std::vector<LexiconEntry>> custom_phrases_;
  std::vector<rime::SyllableId> our_to_rime_;
  float base_norm_ = 16.0f;
  float en_base_norm_ = 14.0f;
  mutable std::array<bool, 8> en_t9_built_{};
  mutable std::array<std::vector<EnT9Item>, 8> en_t9_index_;
  mutable std::vector<bool> empty_user_prefix_;
  mutable std::unordered_map<const rime::Table*, PhraseCursor> phrase_cursors_;
  mutable std::unordered_map<std::string, std::string> script_cache_;
  mutable std::string en_lower_buf_;
  mutable std::unique_ptr<TailScores> tail_scores_;
  mutable std::unordered_map<uint16_t, std::vector<CachedCharacter>> single_char_cache_;
  mutable std::unordered_map<std::string, std::vector<LexiconEntry>> user_lookup_cache_;
  bool valid_ = false;
};

void PopulateSessionOptions(rime::Config* config,
                            rime::Context* ctx,
                            InputMode mode,
                            bool has_en_dict,
                            RimeSessionBindingInfo* out_info) {
  if (!out_info) return;
  out_info->fuzzy_flags = ExtractFuzzyFlagsFromConfig(config);
  bool csw_on = has_en_dict;
  if (config) {
    std::string en_tag;
    if (config->GetString("songyan_en/tag", &en_tag)) {
      if (en_tag.empty() || en_tag == "disabled" || en_tag == "none" ||
          en_tag == "songyan_en_disabled") {
        csw_on = false;
      }
    }
    bool explicit_csw = true;
    if (config->GetBool("songyan_csw/enabled", &explicit_csw) && !explicit_csw) {
      csw_on = false;
    }
  }
  out_info->enable_csw = csw_on;

  bool typo_on = true;
  if (config) {
    bool explicit_typo = true;
    if (config->GetBool("songyan_typo/enabled", &explicit_typo)) {
      typo_on = explicit_typo;
    }
  }
  out_info->enable_typo = typo_on;

  bool date_on = (mode == InputMode::kPinyin26 || mode == InputMode::kDoublePinyin);
  if (config && date_on) {
    bool cfg_date = true;
    if (config->GetBool("songyan_date/enabled", &cfg_date)) {
      date_on = cfg_date;
    }
  }
  out_info->enable_date_triggers = date_on;

  if (ctx) {
    out_info->enable_emoji = ctx->get_option("emoji");
    // Strictly decoupled from `songyan_lm.enabled` so disabling the neural LM in
    // settings never silently disables normal UserDictionary learning.
    out_info->privacy_guard = (ctx->get_property("no_personalized_learning") == "1");
    out_info->context_left = ctx->get_property("songyan_lm.context");
  }
}

}  // namespace

bool ReadRimeSessionOptions(uintptr_t rime_session_id,
                            InputMode mode,
                            RimeSessionBindingInfo* out_info) {
  if (!out_info) return false;
  auto session = rime::Service::instance().GetSession(rime_session_id);
  if (!session || !session->schema()) return false;
  PopulateSessionOptions(session->schema()->config(), session->context(), mode,
                         out_info->enable_csw, out_info);
  return true;
}

std::shared_ptr<IImeLexicon> ResolveVoiceLexicon(uintptr_t rime_session_id,
                                                  const std::shared_ptr<IImeLexicon>& bound,
                                                  std::string_view bound_schema) {
  auto session = rime::Service::instance().GetSession(rime_session_id);
  if (!session || !session->schema() || !session->context() ||
      session->context()->get_property("no_personalized_learning") == "1")
    return nullptr;
  auto* schema = session->schema();
  std::string source = schema->schema_id();
  auto* config = schema->config();
  std::string dictionary;
  if (!config || !config->GetString("translator/dictionary", &dictionary)) return nullptr;
  if (source.compare(0, 9, "keyboard_") == 0) {
    const auto suffix = source.substr(source.rfind('_'));
    std::string adapter;
    if ((suffix != "_9" && suffix != "_14" && suffix != "_18") ||
        !config->GetString("keyboard_adapter/adapter_schema", &adapter) || adapter != source ||
        !config->GetString("keyboard_adapter/source_schema", &source))
      return nullptr;
  }
  const auto route = RouteSongyanSchema(source);
  if (!route.handled ||
      dictionary != (IsJyutpingMode(route.mode) ? "songyan_jyutping" : "songyan_pinyin"))
    return nullptr;
  if (bound && source == bound_schema) return bound;
  return std::make_shared<RimeTableLexicon>(schema, session->context(), route.mode,
                                            route.dp_layout, source, /*review_only=*/true);
}

std::shared_ptr<IImeLexicon> CreateRimeTableLexiconForSession(
    uintptr_t rime_session_id,
    bool is_t9_layout,
    RimeSessionBindingInfo* out_info) {
  if (out_info) *out_info = RimeSessionBindingInfo{};
  auto session = rime::Service::instance().GetSession(rime_session_id);
  if (!session || !session->schema()) return nullptr;

  rime::Schema* schema = session->schema();
  rime::Context* ctx = session->context();
  std::string effective_schema_id = schema->schema_id();
  SchemaRoute route = RouteSongyanSchema(effective_schema_id, is_t9_layout);
  if (!route.handled && is_t9_layout && schema->config()) {
    // Generated 9-key companion schemas (`keyboard_<hash>_9`) declare their canonical parent
    // under `keyboard_adapter/source_schema`; route them natively when T9 layout is active.
    std::string source_schema_id;
    if (schema->config()->GetString("keyboard_adapter/source_schema", &source_schema_id) &&
        !source_schema_id.empty()) {
      const SchemaRoute src_route = RouteSongyanSchema(source_schema_id, /*is_t9_layout=*/true);
      if (src_route.handled) {
        effective_schema_id = source_schema_id;
        route = src_route;
      }
    }
  }
  if (!route.handled) return nullptr;  // Fail closed to librime for non-Songyan schemas.

  auto lex =
      std::make_shared<RimeTableLexicon>(schema, ctx, route.mode, route.dp_layout,
                                         effective_schema_id);
  if (!lex->IsValid()) return nullptr;

  if (out_info) {
    out_info->valid = true;
    out_info->schema_id = effective_schema_id;
    out_info->mode = route.mode;
    out_info->dp_layout = route.dp_layout;
    out_info->allowed_packs =
        ExtractAllowedPacksFromConfig(schema->config(), route.allowed_packs);
    PopulateSessionOptions(schema->config(), ctx, route.mode, lex->HasEnglishDict(), out_info);
  }
  return lex;
}
#endif

}  // namespace songyan::ime
