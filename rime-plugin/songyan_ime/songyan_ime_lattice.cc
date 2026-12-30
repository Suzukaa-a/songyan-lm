// Original Songyan implementation; GPL-3.0-only (see repository LICENSE).
// Unified SyllableLattice builder across 26-key Full Pinyin, 6 Double Pinyin
// layouts, 9-key T9, and Cantonese Jyutping.
#include "songyan_ime_lattice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace songyan::ime {

namespace {

constexpr float kPenaltyFuzzy = 0.45f;
constexpr float kPenaltyAbbrev = 1.65f;
constexpr float kPenaltyT9FallbackAbbrev = 2.25f;
constexpr float kPenaltyPrefix = 0.85f;
constexpr float kPenaltyJyutpingForgive = 0.40f;
constexpr float kPenaltyTypoSubBase = 1.25f;
constexpr float kPenaltyTypoSwap = 1.55f;
constexpr float kPenaltyTypoDoubleTap = 1.30f;

// Interjection / dialect-only Mandarin syllables that should not crowd the 9-key rail
// or hijack normal multi-digit T9 parsing.
bool IsMandarinRailJunk(std::string_view sp) {
  return sp == "ng" || sp == "m" || sp == "n" || sp == "hm" || sp == "hng" ||
         sp == "r" || sp == "lo" || sp == "fiao" || sp == "eng" || sp == "den" ||
         sp == "dia" || sp == "chua" || sp == "nou" || sp == "kei" || sp == "tei";
}

// -----------------------------------------------------------------------------
// Static Process-Lifetime Automatons (zero heap churn on keystrokes).
// -----------------------------------------------------------------------------

class T9DigitAutomaton {
 public:
  struct Node {
    std::array<int32_t, 8> child{{-1, -1, -1, -1, -1, -1, -1, -1}};
    std::vector<uint16_t> exact_ids;
    std::vector<uint16_t> abbrev_ids;
    std::vector<uint16_t> prefix_ids;
  };

  static const T9DigitAutomaton& Instance() {
    static const T9DigitAutomaton* kInst = new T9DigitAutomaton();
    return *kInst;
  }

  const Node* Walk(std::string_view digits) const {
    int32_t cur = 0;
    for (char ch : digits) {
      if (ch < '2' || ch > '9') return nullptr;
      const int32_t nxt = nodes_[static_cast<size_t>(cur)].child[static_cast<size_t>(ch - '2')];
      if (nxt < 0) return nullptr;
      cur = nxt;
    }
    return &nodes_[static_cast<size_t>(cur)];
  }

 private:
  T9DigitAutomaton() {
    nodes_.emplace_back();
    for (uint16_t id = 0; id < kMandarinSyllableCount; ++id) {
      const auto& spec = kMandarinSyllables[id];
      const std::string_view d(spec.digits);
      int32_t cur = 0;
      for (size_t i = 0; i < d.size(); ++i) {
        const size_t idx = static_cast<size_t>(d[i] - '2');
        if (nodes_[static_cast<size_t>(cur)].child[idx] < 0) {
          const int32_t nid = static_cast<int32_t>(nodes_.size());
          nodes_[static_cast<size_t>(cur)].child[idx] = nid;
          nodes_.emplace_back();
        }
        cur = nodes_[static_cast<size_t>(cur)].child[idx];
        const size_t depth = i + 1;
        if (depth == d.size()) {
          nodes_[static_cast<size_t>(cur)].exact_ids.push_back(id);
        } else {
          nodes_[static_cast<size_t>(cur)].prefix_ids.push_back(id);
          // Every syllable's 1st letter (including zh/ch/sh) is a valid 1-key abbrev,
          // plus 2-key digraph initials (zh/ch/sh) at depth == 2.
          if (depth == 1 || (spec.initial_len == 2 && depth == 2)) {
            nodes_[static_cast<size_t>(cur)].abbrev_ids.push_back(id);
          }
        }
      }
    }
    auto by_rank = [](uint16_t a, uint16_t b) {
      return kMandarinSyllables[a].common_rank < kMandarinSyllables[b].common_rank;
    };
    for (auto& node : nodes_) {
      std::sort(node.exact_ids.begin(), node.exact_ids.end(), by_rank);
      std::sort(node.abbrev_ids.begin(), node.abbrev_ids.end(), by_rank);
      std::sort(node.prefix_ids.begin(), node.prefix_ids.end(), by_rank);
    }
  }

  std::vector<Node> nodes_;
};

class AlphaSyllableTrie {
 public:
  struct Node {
    std::array<int32_t, 26> child{};
    std::vector<uint16_t> exact_ids;
    std::vector<uint16_t> forgiving_ids;  // Jyutping forgiving derivations.
    std::vector<uint16_t> abbrev_ids;
    std::vector<uint16_t> prefix_ids;

    Node() { child.fill(-1); }
  };

  static const AlphaSyllableTrie& Mandarin() {
    static const AlphaSyllableTrie* kInst = new AlphaSyllableTrie(false);
    return *kInst;
  }

  static const AlphaSyllableTrie& Jyutping() {
    static const AlphaSyllableTrie* kInst = new AlphaSyllableTrie(true);
    return *kInst;
  }

  const Node* Walk(std::string_view letters) const {
    int32_t cur = 0;
    for (char ch : letters) {
      if (ch < 'a' || ch > 'z') return nullptr;
      const int32_t nxt = nodes_[static_cast<size_t>(cur)].child[static_cast<size_t>(ch - 'a')];
      if (nxt < 0) return nullptr;
      cur = nxt;
    }
    return &nodes_[static_cast<size_t>(cur)];
  }

 private:
  int32_t EnsurePath(std::string_view s) {
    int32_t cur = 0;
    for (char ch : s) {
      if (ch < 'a' || ch > 'z') return -1;
      const size_t idx = static_cast<size_t>(ch - 'a');
      if (nodes_[static_cast<size_t>(cur)].child[idx] < 0) {
        const int32_t nid = static_cast<int32_t>(nodes_.size());
        nodes_[static_cast<size_t>(cur)].child[idx] = nid;
        nodes_.emplace_back();
      }
      cur = nodes_[static_cast<size_t>(cur)].child[idx];
    }
    return cur;
  }

  static void PushUnique(std::vector<uint16_t>& vec, uint16_t id) {
    for (uint16_t x : vec) {
      if (x == id) return;
    }
    vec.push_back(id);
  }

  explicit AlphaSyllableTrie(bool jyutping) {
    nodes_.emplace_back();
    if (!jyutping) {
      for (uint16_t id = 0; id < kMandarinSyllableCount; ++id) {
        const auto& spec = kMandarinSyllables[id];
        const std::string_view s(spec.spelling);
        int32_t cur = 0;
        for (size_t i = 0; i < s.size(); ++i) {
          const size_t idx = static_cast<size_t>(s[i] - 'a');
          if (nodes_[static_cast<size_t>(cur)].child[idx] < 0) {
            const int32_t nid = static_cast<int32_t>(nodes_.size());
            nodes_[static_cast<size_t>(cur)].child[idx] = nid;
            nodes_.emplace_back();
          }
          cur = nodes_[static_cast<size_t>(cur)].child[idx];
          const size_t depth = i + 1;
          if (depth == s.size()) {
            PushUnique(nodes_[static_cast<size_t>(cur)].exact_ids, id);
          } else {
            PushUnique(nodes_[static_cast<size_t>(cur)].prefix_ids, id);
            if (depth == 1 || (spec.initial_len == 2 && depth == 2)) {
              PushUnique(nodes_[static_cast<size_t>(cur)].abbrev_ids, id);
            }
          }
        }
        // Standard ü/v user variants matching songyan_algebra.yaml.
        if (s == "lve") {
          const int32_t n = EnsurePath("lue");
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].exact_ids, id);
        } else if (s == "nve") {
          const int32_t n = EnsurePath("nue");
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].exact_ids, id);
        } else if (s.size() >= 2 &&
                   (s[0] == 'j' || s[0] == 'q' || s[0] == 'x' || s[0] == 'y') &&
                   s[1] == 'u') {
          std::string alt(s);
          alt[1] = 'v';
          const int32_t n = EnsurePath(alt);
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].exact_ids, id);
        }
      }
      auto by_rank = [](uint16_t a, uint16_t b) {
        return kMandarinSyllables[a].common_rank < kMandarinSyllables[b].common_rank;
      };
      for (auto& node : nodes_) {
        std::sort(node.exact_ids.begin(), node.exact_ids.end(), by_rank);
        std::sort(node.abbrev_ids.begin(), node.abbrev_ids.end(), by_rank);
        std::sort(node.prefix_ids.begin(), node.prefix_ids.end(), by_rank);
      }
    } else {
      for (uint16_t id = 0; id < kJyutpingSyllableCount; ++id) {
        const std::string_view s(kJyutpingSyllables[id].spelling);
        int32_t cur = 0;
        const bool is_digraph_init =
            (s.size() > 2 && ((s[0] == 'g' && s[1] == 'w') ||
                              (s[0] == 'k' && s[1] == 'w') ||
                              (s[0] == 'n' && s[1] == 'g')));
        for (size_t i = 0; i < s.size(); ++i) {
          const size_t idx = static_cast<size_t>(s[i] - 'a');
          if (nodes_[static_cast<size_t>(cur)].child[idx] < 0) {
            const int32_t nid = static_cast<int32_t>(nodes_.size());
            nodes_[static_cast<size_t>(cur)].child[idx] = nid;
            nodes_.emplace_back();
          }
          cur = nodes_[static_cast<size_t>(cur)].child[idx];
          const size_t depth = i + 1;
          if (depth == s.size()) {
            PushUnique(nodes_[static_cast<size_t>(cur)].exact_ids, id);
          } else {
            PushUnique(nodes_[static_cast<size_t>(cur)].prefix_ids, id);
            if (depth == 1 || (is_digraph_init && depth == 2)) {
              PushUnique(nodes_[static_cast<size_t>(cur)].abbrev_ids, id);
            }
          }
        }

        // HK everyday forgiving derivations from songyan_jyutping.schema.yaml.
        auto is_vowel = [](char c) {
          return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
        };
        if (s.size() >= 3 && s[0] == 'n' && s[1] == 'g' && is_vowel(s[2])) {
          const int32_t n = EnsurePath(s.substr(2));
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].forgiving_ids, id);
        }
        if (s.size() >= 2 && s[0] == 'n' && is_vowel(s[1])) {
          std::string alt("l");
          alt.append(s.substr(1));
          const int32_t n = EnsurePath(alt);
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].forgiving_ids, id);
        }
        if (s.size() >= 3 && (s[0] == 'g' || s[0] == 'k') && s[1] == 'w' && s[2] == 'o') {
          std::string alt(1, s[0]);
          alt.append(s.substr(2));
          const int32_t n = EnsurePath(alt);
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].forgiving_ids, id);
        }
        if (s.size() >= 3 && s.substr(0, 3) == "jyu") {
          std::string alt("yu");
          alt.append(s.substr(3));
          const int32_t n = EnsurePath(alt);
          if (n >= 0) PushUnique(nodes_[static_cast<size_t>(n)].forgiving_ids, id);
        }
      }
      auto by_rank = [](uint16_t a, uint16_t b) {
        return kJyutpingSyllables[a].common_rank < kJyutpingSyllables[b].common_rank;
      };
      for (auto& node : nodes_) {
        std::sort(node.exact_ids.begin(), node.exact_ids.end(), by_rank);
        std::sort(node.forgiving_ids.begin(), node.forgiving_ids.end(), by_rank);
        std::sort(node.abbrev_ids.begin(), node.abbrev_ids.end(), by_rank);
        std::sort(node.prefix_ids.begin(), node.prefix_ids.end(), by_rank);
      }
    }
  }

  std::vector<Node> nodes_;
};

class DoublePinyinAutomaton {
 public:
  static constexpr size_t kLayoutCount = 6;
  static constexpr size_t kAlphaSize = 27;  // 'a'..'z' (0..25), ';' (26).

  static const DoublePinyinAutomaton& Instance() {
    static const DoublePinyinAutomaton* kInst = new DoublePinyinAutomaton();
    return *kInst;
  }

  static int KeyIndex(char ch, DoublePinyinLayout layout) {
    if (ch >= 'a' && ch <= 'z') return ch - 'a';
    if (ch == ';' &&
        (layout == DoublePinyinLayout::kMicrosoft || layout == DoublePinyinLayout::kSogou)) {
      return 26;
    }
    return -1;
  }

  const std::vector<uint16_t>& LookupPair(DoublePinyinLayout layout, char k0, char k1) const {
    static const std::vector<uint16_t> kEmpty;
    const size_t li = static_cast<size_t>(layout);
    if (li >= kLayoutCount) return kEmpty;
    const int i0 = KeyIndex(k0, layout);
    const int i1 = KeyIndex(k1, layout);
    if (i0 < 0 || i1 < 0) return kEmpty;
    const auto& tbl = tables_[li];
    return tbl.pairs[static_cast<size_t>(i0) * kAlphaSize + static_cast<size_t>(i1)];
  }

  const std::vector<uint16_t>& LookupInitPrefix(DoublePinyinLayout layout, char k0) const {
    static const std::vector<uint16_t> kEmpty;
    const size_t li = static_cast<size_t>(layout);
    if (li >= kLayoutCount) return kEmpty;
    const int i0 = KeyIndex(k0, layout);
    if (i0 < 0) return kEmpty;
    return tables_[li].init_prefixes[static_cast<size_t>(i0)];
  }

 private:
  struct LayoutTable {
    std::array<std::vector<uint16_t>, kAlphaSize * kAlphaSize> pairs;
    std::array<std::vector<uint16_t>, kAlphaSize> init_prefixes;
  };

  DoublePinyinAutomaton() {
    auto push_unique = [](std::vector<uint16_t>& v, uint16_t id) {
      for (uint16_t x : v) {
        if (x == id) return;
      }
      v.push_back(id);
    };
    for (size_t li = 0; li < kLayoutCount; ++li) {
      const auto layout = static_cast<DoublePinyinLayout>(li);
      auto& tbl = tables_[li];
      for (uint16_t id = 0; id < kMandarinSyllableCount; ++id) {
        std::string alt;
        const std::string code =
            EncodeDoublePinyin(kMandarinSyllables[id].spelling, layout, &alt);
        auto add_code = [&](const std::string& c) {
          if (c.size() != 2) return;
          const int i0 = KeyIndex(c[0], layout);
          const int i1 = KeyIndex(c[1], layout);
          if (i0 < 0 || i1 < 0) return;
          push_unique(tbl.pairs[static_cast<size_t>(i0) * kAlphaSize + static_cast<size_t>(i1)], id);
          push_unique(tbl.init_prefixes[static_cast<size_t>(i0)], id);
        };
        add_code(code);
        add_code(alt);
      }
      auto by_rank = [](uint16_t a, uint16_t b) {
        return kMandarinSyllables[a].common_rank < kMandarinSyllables[b].common_rank;
      };
      for (auto& v : tbl.pairs) std::sort(v.begin(), v.end(), by_rank);
      for (auto& v : tbl.init_prefixes) std::sort(v.begin(), v.end(), by_rank);
    }
  }

  std::array<LayoutTable, kLayoutCount> tables_;
};

// Emits an edge if it does not duplicate an equal-or-cheaper edge with the same
// (start, end, syllable_id).
void AddLatticeEdge(std::vector<LatticeEdge>& bucket, const LatticeEdge& edge) {
  for (auto& existing : bucket) {
    if (existing.end == edge.end && existing.syllable_id == edge.syllable_id) {
      if (edge.penalty < existing.penalty ||
          (edge.is_exact && !existing.is_exact)) {
        existing = edge;
      }
      return;
    }
  }
  bucket.push_back(edge);
}

// Width of the consonant initial at the start of `raw`, or 0.
size_t InitialKeys(std::string_view raw) {
  if (raw.empty() ||
      std::string_view("bpmfdtnlgkhjqxzcsryw").find(raw[0]) == std::string_view::npos) return 0;
  return raw.size() > 1 && raw[1] == 'h' && (raw[0] == 'z' || raw[0] == 'c' || raw[0] == 's') ? 2 : 1;
}

bool LookupTouch(const std::vector<TouchOffset>& trace, size_t pos, char ch,
                 float& dx, float& dy) {
  for (auto it = trace.rbegin(); it != trace.rend(); ++it) {
    if (it->pos == pos && it->key == ch) {
      dx = it->dx;
      dy = it->dy;
      return true;
    }
  }
  return false;
}

void RecomputeReachability(SyllableLattice& lat, std::string_view raw_input) {
  const size_t n = lat.length;
  lat.can_reach_end.assign(n + 1, false);
  lat.strict_can_reach_end.assign(n + 1, false);
  lat.can_reach_end[n] = true;
  lat.strict_can_reach_end[n] = true;
  for (size_t i = n; i-- > 0;) {
    if (raw_input[i] == '\'') {
      lat.can_reach_end[i] = lat.can_reach_end[i + 1];
      lat.strict_can_reach_end[i] = lat.strict_can_reach_end[i + 1];
      continue;
    }
    for (const auto& e : lat.edges[i]) {
      size_t next_pos = e.end;
      while (next_pos < n && raw_input[next_pos] == '\'') ++next_pos;
      if (lat.can_reach_end[next_pos]) {
        lat.can_reach_end[i] = true;
      }
      // Trailing 1-key abbrev counts as strict reachability ONLY at the live end of input
      // (`e.end == n`), NOT before an explicit `'` separator; likewise, penalized 1-digit
      // `o`/`e` inside multi-digit T9 (penalty > 1.0f) does not count as strict reachability
      // so `436'943642` keeps `436` strictly as `hen`/`gen` instead of `ge + o`.
      const bool trailing_abbrev = e.is_abbrev && (e.end == n);
      const bool weak_single_vowel =
          (lat.mode == InputMode::kT9NineKey && (e.end - e.start) == 1 && e.penalty >= 1.0f);
      if (!e.is_typo && !weak_single_vowel && (!e.is_abbrev || trailing_abbrev) &&
          lat.strict_can_reach_end[next_pos]) {
        lat.strict_can_reach_end[i] = true;
      }
    }
  }
}

// Derive what the user may type from each dictionary reading. The reverse
// direction loses nonstandard syllables such as "zuang" for "zhuang".
using FuzzyIndex = std::unordered_map<std::string, std::vector<FuzzyReading>>;

}  // namespace

const std::vector<FuzzyReading>& LookupFuzzyReadings(
    const std::string& code, InputMode mode, DoublePinyinLayout layout) {
  constexpr size_t kFull = DoublePinyinAutomaton::kLayoutCount;
  constexpr size_t kT9 = kFull + 1;
  const size_t slot = mode == InputMode::kT9NineKey ? kT9
                      : mode == InputMode::kPinyin26 ? kFull
                      : static_cast<size_t>(layout);
  static std::array<std::once_flag, kT9 + 1> once;
  static std::array<FuzzyIndex, kT9 + 1> indexes;
  auto& index = indexes[slot];
  std::call_once(once[slot], [&] {
    struct Pair {
      std::string_view a, b;
      uint32_t flags;
      std::string_view Other(std::string_view value) const {
        return a == value ? b : (b == value ? a : std::string_view{});
      }
    };
    constexpr Pair initials[] = {{"zh", "z", kFuzzyZhZ}, {"ch", "c", kFuzzyChC},
                                 {"sh", "s", kFuzzyShS}, {"n", "l", kFuzzyNL},
                                 {"r", "l", kFuzzyRL}, {"f", "h", kFuzzyFH}};
    constexpr Pair finals[] = {{"an", "ang", kFuzzyAnAng}, {"en", "eng", kFuzzyEnEng},
                               {"in", "ing", kFuzzyInIng}, {"ian", "iang", kFuzzyIanIang},
                               {"uan", "uang", kFuzzyUanUang}};
    for (uint16_t id = 0; id < kMandarinSyllableCount; ++id) {
      const auto& syllable = kMandarinSyllables[id];
      const std::string_view canonical(syllable.spelling);
      if (mode == InputMode::kT9NineKey && IsMandarinRailJunk(canonical)) continue;
      const auto initial = canonical.substr(0, syllable.initial_len);
      const auto final = canonical.substr(syllable.initial_len);
      auto add = [&](std::string spelling, uint32_t flags) {
        if (mode == InputMode::kDoublePinyin) {
          std::string alt;
          const auto code = EncodeDoublePinyin(spelling, layout, &alt);
          if (!code.empty()) index[code].push_back({spelling, id, flags});
          if (!alt.empty()) index[alt].push_back({spelling, id, flags});
        } else if (mode == InputMode::kT9NineKey) {
          index[LettersToT9Digits(spelling)].push_back({spelling, id, flags});
        } else {
          index[spelling].push_back({spelling, id, flags});
          if (spelling == "lve" || spelling == "nve") {
            spelling[1] = 'u';
          } else if (spelling.size() >= 2 && spelling[1] == 'u' &&
                     std::string_view("jqxy").find(spelling[0]) != std::string_view::npos) {
            spelling[1] = 'v';
          } else {
            return;
          }
          index[spelling].push_back({spelling, id, flags});
        }
      };
      auto add_finals = [&](std::string_view onset, uint32_t flags) {
        if (flags) add(std::string(onset).append(final), flags);
        for (const auto& pair : finals) {
          const auto alt = pair.Other(final);
          if (!alt.empty()) add(std::string(onset).append(alt), flags | pair.flags);
        }
      };
      add_finals(initial, kFuzzyNone);
      for (const auto& pair : initials) {
        const auto alt = pair.Other(initial);
        if (!alt.empty()) add_finals(alt, pair.flags);
      }
    }
  });
  static const std::vector<FuzzyReading> empty;
  const auto it = index.find(code);
  return it == index.end() ? empty : it->second;
}

bool IsModeInputKey(char ch, InputMode mode, DoublePinyinLayout dp_layout) {
  if (ch == '\'') return true;
  if (mode == InputMode::kT9NineKey) return IsT9Digit(ch);
  if (ch >= 'a' && ch <= 'z') return true;
  if (ch >= 'A' && ch <= 'Z') return true;
  if (mode == InputMode::kDoublePinyin && ch == ';' &&
      (dp_layout == DoublePinyinLayout::kMicrosoft || dp_layout == DoublePinyinLayout::kSogou)) {
    return true;
  }
  return false;
}

SyllableLattice BuildSyllableLattice(
    std::string_view raw_input,
    const FrontendOptions& opts,
    const std::vector<PrefixLock>& locks,
    const std::vector<TouchOffset>& touch_trace) {
  SyllableLattice lat;
  lat.mode = opts.mode;
  lat.length = raw_input.size();
  lat.edges.resize(lat.length);
  lat.separator_after.assign(lat.length, false);
  for (size_t i = 0; i < lat.length; ++i) {
    if (raw_input[i] == '\'') lat.separator_after[i] = true;
  }
  if (lat.length == 0) {
    lat.can_reach_end = {true};
    lat.strict_can_reach_end = {true};
    return lat;
  }

  // Lowercase copy for uniform matching (keep original case intact in raw_input).
  std::string lower(raw_input.size(), '\0');
  for (size_t i = 0; i < raw_input.size(); ++i) {
    char c = raw_input[i];
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    lower[i] = c;
  }

  // Track positions locked by prefix locks.
  std::vector<int> lock_at_pos(lat.length, -1);
  for (size_t li = 0; li < locks.size(); ++li) {
    const auto& lk = locks[li];
    if (lk.start >= lat.length || lk.end > lat.length || lk.start >= lk.end) continue;
    for (size_t p = lk.start; p < lk.end; ++p) {
      lock_at_pos[p] = static_cast<int>(li);
    }
    LatticeEdge e;
    e.start = lk.start;
    e.end = lk.end;
    e.syllable_id = lk.syllable_id;
    e.is_exact = true;
    e.penalty = 0.0f;
    AddLatticeEdge(lat.edges[lk.start], e);
  }

  auto span_touches_lock = [&](size_t s, size_t e) {
    for (size_t p = s; p < e; ++p) {
      if (lock_at_pos[p] >= 0) return true;
    }
    return false;
  };
  auto span_has_sep = [&](size_t s, size_t e) {
    for (size_t p = s; p < e; ++p) {
      if (lower[p] == '\'') return true;
    }
    return false;
  };

  const bool fuzzy = opts.fuzzy_flags && !IsJyutpingMode(opts.mode);
  auto add_fuzzy = [&](size_t start, size_t length) {
    for (const auto& reading : LookupFuzzyReadings(lower.substr(start, length), opts.mode,
                                                    opts.dp_layout)) {
      if ((reading.flags & opts.fuzzy_flags) != reading.flags) continue;
      LatticeEdge edge;
      edge.start = static_cast<uint16_t>(start);
      edge.end = static_cast<uint16_t>(start + length);
      edge.syllable_id = reading.id;
      edge.is_fuzzy = true;
      edge.penalty = kPenaltyFuzzy;
      AddLatticeEdge(lat.edges[start], edge);
    }
  };

  const size_t n = lat.length;

  // ---------------------------------------------------------------------------
  // Mode 1: 9-Key T9
  // ---------------------------------------------------------------------------
  if (opts.mode == InputMode::kT9NineKey) {
    const auto& trie = T9DigitAutomaton::Instance();
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      const size_t max_len = std::min(kMaxSyllableKeys, n - i);
      for (size_t len = 1; len <= max_len; ++len) {
        if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
        if (fuzzy) add_fuzzy(i, len);
        const auto* node = trie.Walk(std::string_view(lower.data() + i, len));
        if (!node && fuzzy) continue;
        if (!node) break;

        for (uint16_t id : node->exact_ids) {
          const std::string_view sp(kMandarinSyllables[id].spelling);
          if (IsMandarinRailJunk(sp)) continue;
          // Demote 1-digit `o` inside multi-digit strings so it doesn't fragment `ni/mi/wo`.
          const float single_vowel_pen =
              (len == 1 && n > 1 && (sp == "o" || sp == "e")) ? 1.40f : 0.0f;
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + len);
          e.syllable_id = id;
          e.is_exact = true;
          e.penalty = single_vowel_pen;
          AddLatticeEdge(lat.edges[i], e);
        }
        // Trailing prefix completion at the live end of input (e.g. `9674` -> `74` has
        // exact `qi/ri/si` AND prefix `shi/shuo/shen/sheng` so `我是` wins!). Do NOT emit
        // prefix completions before an explicit completed `'` separator unless no exact exists.
        const bool at_live_end = (i + len == n);
        const bool at_seg_end = at_live_end || (lower[i + len] == '\'');
        if ((at_live_end || (at_seg_end && node->exact_ids.empty())) && len >= 2 &&
            !node->prefix_ids.empty()) {
          const bool has_long_exact = (len >= 4 && !node->exact_ids.empty());
          const size_t cap = std::min<size_t>(node->prefix_ids.size(), has_long_exact ? 4 : 12);
          const float pref_base = kPenaltyPrefix + (has_long_exact ? 1.40f : 0.0f);
          for (size_t k = 0; k < cap; ++k) {
            const uint16_t pid = node->prefix_ids[k];
            if (IsMandarinRailJunk(kMandarinSyllables[pid].spelling)) continue;
            LatticeEdge e;
            e.start = static_cast<uint16_t>(i);
            e.end = static_cast<uint16_t>(i + len);
            e.syllable_id = pid;
            e.is_prefix = true;
            e.penalty = pref_base + 0.015f * static_cast<float>(k);
            AddLatticeEdge(lat.edges[i], e);
          }
        }
        // Single-digit initial abbreviation at segment end (e.g. `436943642` -> trailing `2`
        // completes `chang` for `很正常`, or typing past 10 digits on keys 4/5/7/8/9).
        if ((opts.enable_abbrev || at_live_end) && len == 1 && at_seg_end &&
            !node->abbrev_ids.empty()) {
          const size_t cap = std::min<size_t>(
              node->abbrev_ids.size(), n == 1 ? 64 : (n <= 10 ? 32 : 20));
          const float base_pen = (n > 1) ? 3.55f : kPenaltyAbbrev;
          for (size_t k = 0; k < cap; ++k) {
            const uint16_t aid = node->abbrev_ids[k];
            if (IsMandarinRailJunk(kMandarinSyllables[aid].spelling)) continue;
            LatticeEdge e;
            e.start = static_cast<uint16_t>(i);
            e.end = static_cast<uint16_t>(i + 1);
            e.syllable_id = aid;
            e.is_abbrev = true;
            e.penalty = base_pen + 0.005f * static_cast<float>(k);
            AddLatticeEdge(lat.edges[i], e);
          }
        }
      }
    }
    RecomputeReachability(lat, lower);

    // Fallback: ONLY when strict exact/prefix/trailing-abbrev parsing fails to reach end
    // (e.g. pure consonant T9 abbrev like `57` -> `老师/计算`, or unparseable mid-sentence
    // gaps / long initial strings), allow bounded 1-digit abbrev without blowing up fanout.
    if (opts.enable_abbrev && !lat.strict_can_reach_end[0] && n <= 4) {
      const size_t cap_lim = lat.can_reach_end[0] ? 6 : 12;
      for (size_t i = 0; i < n; ++i) {
        if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
        const bool at_seg_end = (i + 1 == n) || (lower[i + 1] == '\'');
        if (at_seg_end) continue;
        const auto* node = trie.Walk(std::string_view(lower.data() + i, 1));
        if (!node || node->abbrev_ids.empty()) continue;
        const size_t cap = std::min<size_t>(node->abbrev_ids.size(), cap_lim);
        for (size_t k = 0; k < cap; ++k) {
          const uint16_t aid = node->abbrev_ids[k];
          if (IsMandarinRailJunk(kMandarinSyllables[aid].spelling)) continue;
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + 1);
          e.syllable_id = aid;
          e.is_abbrev = true;
          e.penalty = kPenaltyT9FallbackAbbrev + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
        }
      }
      RecomputeReachability(lat, lower);
    } else if (opts.enable_abbrev && !lat.can_reach_end[0]) {
      // Pass 2a (surgical): populate only positions with zero existing edges first.
      bool added_any = false;
      for (size_t i = 0; i < n; ++i) {
        if (lock_at_pos[i] >= 0 || lower[i] == '\'' || !lat.edges[i].empty()) continue;
        const auto* node = trie.Walk(std::string_view(lower.data() + i, 1));
        if (!node || node->abbrev_ids.empty()) continue;
        const size_t cap = std::min<size_t>(node->abbrev_ids.size(), 6);
        for (size_t k = 0; k < cap; ++k) {
          const uint16_t aid = node->abbrev_ids[k];
          if (IsMandarinRailJunk(kMandarinSyllables[aid].spelling)) continue;
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + 1);
          e.syllable_id = aid;
          e.is_abbrev = true;
          e.penalty = 3.65f + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
          added_any = true;
        }
      }
      if (added_any) RecomputeReachability(lat, lower);

      // Pass 2b (rare fallback): only if STILL unreachable after filling empty slots.
      if (!lat.can_reach_end[0]) {
        const size_t cap_lim = (n <= 8) ? 6 : 3;
        for (size_t i = 0; i < n; ++i) {
          if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
          const bool at_seg_end = (i + 1 == n) || (lower[i + 1] == '\'');
          if (at_seg_end) continue;
          const auto* node = trie.Walk(std::string_view(lower.data() + i, 1));
          if (!node || node->abbrev_ids.empty()) continue;
          const size_t cap = std::min<size_t>(node->abbrev_ids.size(), cap_lim);
          for (size_t k = 0; k < cap; ++k) {
            const uint16_t aid = node->abbrev_ids[k];
            if (IsMandarinRailJunk(kMandarinSyllables[aid].spelling)) continue;
            LatticeEdge e;
            e.start = static_cast<uint16_t>(i);
            e.end = static_cast<uint16_t>(i + 1);
            e.syllable_id = aid;
            e.is_abbrev = true;
            e.penalty = 3.65f + 0.01f * static_cast<float>(k);
            AddLatticeEdge(lat.edges[i], e);
          }
        }
        RecomputeReachability(lat, lower);
      }
    }
    return lat;
  }

  // ---------------------------------------------------------------------------
  // Mode 2: Double Pinyin (All 6 Layouts)
  // ---------------------------------------------------------------------------
  if (opts.mode == InputMode::kDoublePinyin) {
    const auto& dp = DoublePinyinAutomaton::Instance();
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      // Exact 2-key double-pinyin code.
      if (i + 2 <= n && !span_touches_lock(i, i + 2) && !span_has_sep(i, i + 2)) {
        const auto& base_ids = dp.LookupPair(opts.dp_layout, lower[i], lower[i + 1]);
        for (uint16_t id : base_ids) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + 2);
          e.syllable_id = id;
          e.is_exact = true;
          AddLatticeEdge(lat.edges[i], e);
        }
        if (fuzzy) add_fuzzy(i, 2);
      }
      // Trailing odd key (mid-syllable completion at segment end).
      const bool at_seg_end = (i + 1 == n) || (lower[i + 1] == '\'');
      if (at_seg_end) {
        const auto& pref_ids = dp.LookupInitPrefix(opts.dp_layout, lower[i]);
        const size_t cap = std::min<size_t>(pref_ids.size(), 10);
        for (size_t k = 0; k < cap; ++k) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + 1);
          e.syllable_id = pref_ids[k];
          e.is_prefix = true;
          e.penalty = kPenaltyPrefix + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
        }
      }
    }
    RecomputeReachability(lat, lower);

    // Localized 1-edit QWERTY typo recovery for broken Double Pinyin pairs.
    if (opts.enable_typo && !lat.can_reach_end[0] && n >= 2 && (n % 2) == 0) {
      for (size_t i = 0; i + 2 <= n; i += 2) {
        if (!lat.edges[i].empty() || span_touches_lock(i, i + 2) || span_has_sep(i, i + 2)) {
          continue;
        }
        // Try QWERTY neighbor substitution on either key of the broken pair.
        for (int off = 0; off < 2; ++off) {
          const size_t p = i + static_cast<size_t>(off);
          float dx = 0.0f, dy = 0.0f;
          LookupTouch(touch_trace, p, lower[p], dx, dy);
          for (const auto& nb : GetQwertyNeighbors(lower[p])) {
            const char k0 = (off == 0) ? nb.key : lower[i];
            const char k1 = (off == 1) ? nb.key : lower[i + 1];
            const auto& ids = dp.LookupPair(opts.dp_layout, k0, k1);
            if (ids.empty()) continue;
            const float tc = TouchAdjustedNeighborCost(lower[p], nb.key, nb.dist, dx, dy);
            for (uint16_t id : ids) {
              LatticeEdge e;
              e.start = static_cast<uint16_t>(i);
              e.end = static_cast<uint16_t>(i + 2);
              e.syllable_id = id;
              e.is_typo = true;
              e.penalty = kPenaltyTypoSubBase + 0.55f * tc;
              AddLatticeEdge(lat.edges[i], e);
            }
          }
        }
        // Try internal swap of the 2 keys.
        if (lower[i] != lower[i + 1]) {
          const auto& ids = dp.LookupPair(opts.dp_layout, lower[i + 1], lower[i]);
          for (uint16_t id : ids) {
            LatticeEdge e;
            e.start = static_cast<uint16_t>(i);
            e.end = static_cast<uint16_t>(i + 2);
            e.syllable_id = id;
            e.is_typo = true;
            e.penalty = kPenaltyTypoSwap;
            AddLatticeEdge(lat.edges[i], e);
          }
        }
      }
      RecomputeReachability(lat, lower);
    }
    return lat;
  }

  // ---------------------------------------------------------------------------
  // Mode 3 & Mode 4: 26-Key Full Pinyin & Cantonese Jyutping
  // ---------------------------------------------------------------------------
  const bool is_jp = (opts.mode == InputMode::kJyutping);
  const auto& trie = is_jp ? AlphaSyllableTrie::Jyutping() : AlphaSyllableTrie::Mandarin();

  // Pass 1: Strict exact + fuzzy (Mandarin) / forgiving (Jyutping) + abbrev + trailing prefix.
  for (size_t i = 0; i < n; ++i) {
    if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
    const size_t max_len = std::min(kMaxSyllableKeys, n - i);
    for (size_t len = 1; len <= max_len; ++len) {
      if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
      if (fuzzy) add_fuzzy(i, len);
      const auto* node = trie.Walk(std::string_view(lower.data() + i, len));
      if (!node && fuzzy) continue;
      if (!node) break;
      for (uint16_t id : node->exact_ids) {
        LatticeEdge e;
        e.start = static_cast<uint16_t>(i);
        e.end = static_cast<uint16_t>(i + len);
        e.syllable_id = id;
        e.is_exact = true;
        AddLatticeEdge(lat.edges[i], e);
      }

      if (is_jp && opts.enable_jyutping_forgiving) {
        for (uint16_t id : node->forgiving_ids) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + len);
          e.syllable_id = id;
          e.is_fuzzy = true;
          e.penalty = kPenaltyJyutpingForgive;
          AddLatticeEdge(lat.edges[i], e);
        }
      }
    }
  }

  // Check if a clean (exact/fuzzy only, no abbrev/prefix) parse covers the input.
  std::vector<bool> strict_reach(n + 1, false);
  strict_reach[n] = true;
  for (size_t i = n; i-- > 0;) {
    if (lower[i] == '\'') {
      strict_reach[i] = strict_reach[i + 1];
      continue;
    }
    for (const auto& e : lat.edges[i]) {
      if (!e.is_exact && !e.is_fuzzy) continue;
      size_t nxt = e.end;
      while (nxt < n && lower[nxt] == '\'') ++nxt;
      if (strict_reach[nxt]) {
        strict_reach[i] = true;
        break;
      }
    }
  }

  // Emit trailing unfinished-syllable prefixes ONLY when no clean exact/fuzzy parse covers
  // the input, so valid exact syllables (`hen`, `jing`, `hang`, `ken`, `huigun`) are never
  // split into `exact + trailing_1char_prefix` (`he+ni`, `jin+guan`, `hui+gu+ni`).
  if (!strict_reach[0]) {
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      const size_t max_len = std::min(kMaxSyllableKeys, n - i);
      for (size_t len = 1; len <= max_len; ++len) {
        if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
        const bool at_seg_end = (i + len == n) || (lower[i + len] == '\'');
        if (!at_seg_end) continue;
        const auto* node = trie.Walk(std::string_view(lower.data() + i, len));
        if (!node || !node->exact_ids.empty() || node->prefix_ids.empty()) continue;
        const size_t cap = std::min<size_t>(node->prefix_ids.size(), 10);
        for (size_t k = 0; k < cap; ++k) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + len);
          e.syllable_id = node->prefix_ids[k];
          e.is_prefix = true;
          e.penalty = kPenaltyPrefix + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
        }
      }
    }
  }

  // Detect accidental double-vowel fat-fingers (`woyijingdaoole` -> `dao`, `buhaoshuoo` -> `shuo`,
  // `dengyixiaa` -> `xia`) even when bare `o`/`e`/`a` makes strict_reach true. Require a preceding
  // multi-letter exact syllable (`len >= 2`) so standalone `aa`/`oo`/`ee` interjections stay intact.
  if (!is_jp && opts.enable_typo && n >= 4) {
    for (size_t i = 1; i + 1 < n; ++i) {
      const char v = lower[i];
      if ((v != 'o' && v != 'e' && v != 'a') || lower[i + 1] != v) continue;
      if (span_touches_lock(i, i + 2) || span_has_sep(i, i + 2)) continue;
      const size_t s0 = (i + 1 >= kMaxSyllableKeys) ? (i + 1 - kMaxSyllableKeys) : 0;
      for (size_t s = s0; s < i; ++s) {
        if (lock_at_pos[s] >= 0 || span_touches_lock(s, i + 2) || span_has_sep(s, i + 2)) continue;
        std::vector<uint16_t> dup_ids;
        for (const auto& ed : lat.edges[s]) {
          if (ed.is_exact && ed.end == i + 1 && (ed.end - ed.start) >= 2) {
            dup_ids.push_back(ed.syllable_id);
          }
        }
        for (uint16_t id : dup_ids) {
          LatticeEdge ce;
          ce.start = static_cast<uint16_t>(s);
          ce.end = static_cast<uint16_t>(i + 2);
          ce.syllable_id = id;
          ce.is_typo = true;
          ce.penalty = kPenaltyTypoDoubleTap;
          AddLatticeEdge(lat.edges[s], ce);
        }
      }
    }
  }

  // Compute forward exact/fuzzy reachability alongside backward `strict_reach` to
  // distinguish intentional acronyms (`nh`, `zg`, `zgs`, `jttqzbc`) from full-pinyin
  // sentences containing a localized typo (`beijjng`, `huigyn`, `damgchuxian...`).
  std::vector<bool> fwd_exact(n + 1, false);
  fwd_exact[0] = true;
  for (size_t i = 0; i < n; ++i) {
    if (!fwd_exact[i]) continue;
    if (lower[i] == '\'') {
      fwd_exact[i + 1] = true;
      continue;
    }
    for (const auto& e : lat.edges[i]) {
      if (!e.is_exact && !e.is_fuzzy) continue;
      size_t nxt = e.end;
      while (nxt < n && lower[nxt] == '\'') ++nxt;
      fwd_exact[nxt] = true;
    }
  }
  size_t max_fwd = 0;
  for (size_t i = n; i > 0; --i) {
    if (fwd_exact[i]) {
      max_fwd = i;
      break;
    }
  }
  size_t min_bwd = n;
  for (size_t i = 0; i < n; ++i) {
    if (strict_reach[i]) {
      min_bwd = i;
      break;
    }
  }
  const bool looks_like_abbrev = (n <= 4) || (max_fwd + (n - min_bwd) < n / 2);

  // Detect live trailing 2-initial Mandarin abbreviation after an exact prefix (`womenjs` ->
  // `wo men + j + s`, `woqucd` -> `wo qu + c + d`, `zhegedb` -> `zhe ge + d + b`, `zhegepm`,
  // `zhegejs`) so mid-word abbrev suppression & Pass-2a deletion never cannibalize them.
  auto is_trailing_two_abbrev = [&]() -> bool {
    if (is_jp || !opts.enable_abbrev || n < 4 || !fwd_exact[n - 2] || strict_reach[0]) {
      return false;
    }
    if (lower[n - 2] == lower[n - 1]) return false;
    if (span_touches_lock(n - 2, n) || span_has_sep(n - 2, n)) return false;
    // Exclude collision-audited 2-letter CSW acronyms (`pr`, `ui`, `ok`, `id`, `ip`, `qa`, etc.).
    const std::string_view tail2(lower.data() + n - 2, 2);
    static constexpr const char* kCswTail2[] = {
        "ui", "ok", "pr", "ux", "os", "qa", "vr", "vs", "tv", "io", "vm", "uv", "id", "ip"};
    for (const char* code : kCswTail2) {
      if (tail2 == code) return false;
    }
    const auto* n1 = trie.Walk(std::string_view(lower.data() + n - 2, 1));
    const auto* n2 = trie.Walk(std::string_view(lower.data() + n - 1, 1));
    return n1 && !n1->abbrev_ids.empty() && n2 && !n2->abbrev_ids.empty();
  }();

  // One initial in front of complete syllables (`h yong de ya`) abbreviates a word of
  // its own. Dropping it as a stray key would lose something the user typed on purpose.
  if (!is_jp && opts.enable_abbrev && !strict_reach[0] && lock_at_pos[0] < 0) {
    const size_t width = InitialKeys(lower);
    const auto* head = trie.Walk(std::string_view(lower.data(), width));
    if (width < n && strict_reach[width] && InitialKeys(std::string_view(lower).substr(width)) &&
        lower[width] != lower[0] && head && !head->abbrev_ids.empty())
      lat.opening_initial = width;
  }

  // Emit 1-letter / digraph-initial abbreviations ONLY when strict exact/fuzzy parsing
  // fails. For full-pinyin sentences with a localized typo (`!looks_like_abbrev`), only
  // emit abbreviations at the live segment end (e.g. `niyoutubezhangh`) or for a clean
  // trailing 2-initial abbreviation (`womenjs`, `woqucd`, `zhegedb`) so mid-word 1-letter
  // splits (`bei+j+n+g` -> `被军官`, `hui+g+n` -> `灰姑娘`) never overpower typo repairs.
  if (opts.enable_abbrev && !strict_reach[0]) {
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      const size_t max_len = std::min<size_t>(2, n - i);
      for (size_t len = 1; len <= max_len; ++len) {
        if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
        const bool at_seg_end = (i + len == n) || (lower[i + len] == '\'');
        const bool at_tail2_first = (is_trailing_two_abbrev && len == 1 && i == n - 2);
        const bool opening = i == 0 && len == lat.opening_initial;
        if (!looks_like_abbrev && !at_seg_end && !at_tail2_first && !opening) continue;
        const auto* node = trie.Walk(std::string_view(lower.data() + i, len));
        if (!node || node->abbrev_ids.empty()) continue;
        const size_t cap =
            std::min<size_t>(node->abbrev_ids.size(), n <= 4 ? 32 : (n <= 6 ? 24 : 12));
        for (size_t k = 0; k < cap; ++k) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + len);
          e.syllable_id = node->abbrev_ids[k];
          e.is_abbrev = true;
          e.penalty = kPenaltyAbbrev + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
        }
      }
    }
  }

  // Detect trailing `[bpmdtnl]ain` -> `[bpmdtnl]ian` transposition (e.g. `jintain` -> `jintian`).
  if (!is_jp && opts.enable_typo && n >= 5) {
    if (lower[n - 3] == 'a' && lower[n - 2] == 'i' && lower[n - 1] == 'n') {
      const char c = lower[n - 4];
      if (c == 'b' || c == 'p' || c == 'm' || c == 'd' || c == 't' || c == 'n' || c == 'l') {
        const std::string fixed = std::string{c} + "ian";
        const uint16_t sid = LookupMandarinId(fixed);
        if (sid != kInvalidSyllableId && !span_touches_lock(n - 4, n)) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(n - 4);
          e.end = static_cast<uint16_t>(n);
          e.syllable_id = sid;
          e.is_typo = true;
          e.penalty = 0.65f;  // Strong targeted transposition fix.
          AddLatticeEdge(lat.edges[n - 4], e);
        }
      }
    }
  }

  auto is_qwerty_neighbor = [](char a, char b) -> bool {
    if (a == b) return true;
    for (const auto& nb : GetQwertyNeighbors(a)) {
      if (nb.key == b) return true;
    }
    return false;
  };

  // Helper: true if `[s, e)` is ALREADY completely segmented by exact/fuzzy edges.
  auto span_exact_covered = [&](size_t s, size_t e) -> bool {
    if (s >= e || e > n) return false;
    const size_t span = e - s;
    std::vector<bool> r(span + 1, false);
    r[0] = true;
    for (size_t off = 0; off < span; ++off) {
      if (!r[off]) continue;
      const size_t p = s + off;
      if (lower[p] == '\'') {
        r[off + 1] = true;
        continue;
      }
      for (const auto& ed : lat.edges[p]) {
        if (!ed.is_exact && !ed.is_fuzzy) continue;
        if (ed.end <= e) r[ed.end - s] = true;
      }
    }
    return r[span];
  };

  // Detect genuine Mandarin 简拼 (initial-abbreviation) inputs so Pass-2 typo rewrites
  // never glue/corrupt consonant pairs (`yyds`->`yu+de`, `sjh`->`si+h`, `yhk`->`yu+k`,
  // `nhma`->`nu+ma`, `bsba`->`ba+ba`, `awsl`->`a+w+s+l`, `xas`->`x+a+s`, `wsmle`->`w+s+m+le`)
  // while keeping full-pinyin typo words (`beijjng`, `huigyn`, `zhnogguo`, `womne`, `damg`) intact.
  if (!is_jp && opts.enable_abbrev && !strict_reach[0] && n >= 2 && n <= 8) {
    auto is_vowel_or_v = [](char c) -> bool {
      return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'v';
    };
    auto is_valid_cons_initial = [&](char c) -> bool {
      if (is_vowel_or_v(c)) return false;
      const auto* nd = trie.Walk(std::string_view(&c, 1));
      return nd != nullptr && !nd->abbrev_ids.empty();
    };
    bool all_cons_initials = true;
    bool all_initials_or_aeo = true;
    for (size_t i = 0; i < n; ++i) {
      if (lower[i] == '\'') continue;
      const bool is_ci = is_valid_cons_initial(lower[i]);
      if (!is_ci) {
        all_cons_initials = false;
        if (lower[i] != 'a' && lower[i] != 'e' && lower[i] != 'o') {
          all_initials_or_aeo = false;
        }
      }
    }
    bool has_len2_exact = false;
    for (size_t i = 0; i < n && !has_len2_exact; ++i) {
      for (const auto& ed : lat.edges[i]) {
        if (ed.is_exact && (ed.end - ed.start) >= 2) {
          has_len2_exact = true;
          break;
        }
      }
    }
    if (all_cons_initials || (all_initials_or_aeo && !has_len2_exact && n <= 5)) {
      // Case A: Pure 简拼 (`yyds`, `xswl`, `nsdd`, `bdjw`, `sjh`, `yhk`, `awsl`, `xas`).
      lat.is_jianpin_abbrev = true;
    } else if (n <= 6 && max_fwd <= 1) {
      // Case B: Short mixed 简拼 (`nhma`=`n+h+ma`, `bsba`=`b+s+ba`, `wsmle`=`w+s+m+le`):
      // require >= 2 consonant initials before the first real (non-archaic) exact tail so
      // 1-consonant omission typos (`b`+`cuo`, `k`+`shi`, `w`+`men`) still run typo repair,
      // while archaic `hm` never splits `nh`+`ma`.
      size_t min_bwd_real = n;
      for (size_t i = max_fwd; i < n; ++i) {
        if (!strict_reach[i]) continue;
        bool has_non_junk = false;
        for (const auto& ed : lat.edges[i]) {
          if ((ed.is_exact || ed.is_fuzzy) && strict_reach[ed.end] &&
              !IsMandarinRailJunk(kMandarinSyllables[ed.syllable_id].spelling)) {
            has_non_junk = true;
            break;
          }
        }
        if (has_non_junk) {
          min_bwd_real = i;
          break;
        }
      }
      if (max_fwd + 2 <= min_bwd_real) {
        bool gap_all_cons = true;
        for (size_t i = max_fwd; i < min_bwd_real; ++i) {
          if (lower[i] == '\'') continue;
          if (!is_valid_cons_initial(lower[i])) {
            gap_all_cons = false;
            break;
          }
        }
        if (gap_all_cons) lat.is_jianpin_abbrev = true;
      }
    }
  }

  // Pass 2: Spatial QWERTY 4-edit typo edges ONLY when strict exact/fuzzy parse fails
  // and the input is NOT a pure/mixed 简拼 abbreviation (`!lat.is_jianpin_abbrev`)!
  // Scope deletion (2a) & omission-insertion (2d) to the broken window `[win_lo, win_hi]`
  // around `(max_fwd, min_bwd)` so clean spans are never fragmented into `ima`/`nsa`/`nba`,
  // while allowing within-syllable swap (2b) & neighbor substitution (2c) across `0..n`
  // (guarded by `is_exact_slice` & `span_exact_covered`) so double-typo sentences repair both.
  if (opts.enable_typo && !strict_reach[0] && !lat.is_jianpin_abbrev && n >= 3 && n <= 96) {
    const size_t lo_edge = std::min(max_fwd, min_bwd);
    const size_t hi_edge = std::max(max_fwd, min_bwd);
    const size_t win_lo = (lo_edge > 6) ? (lo_edge - 6) : 0;
    const size_t win_hi = std::min(n, hi_edge + 6);
    std::string buf;
    buf.reserve(kMaxSyllableKeys + 2);
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      const bool in_broken_window = (i >= win_lo && i < win_hi);
      const size_t max_len = std::min(kMaxSyllableKeys + 1, n - i);
      for (size_t len = 1; len <= max_len; ++len) {
        if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
        const std::string_view slice(lower.data() + i, len);
        const auto* exact_slice_node = trie.Walk(slice);
        const bool is_exact_slice =
            (exact_slice_node != nullptr && !exact_slice_node->exact_ids.empty());
        // Never apply deletion (2a) or omission-insertion (2d) across a clean multi-syllable
        // exact span (`moyu` = `mo+yu`, `xiangya` = `xiang+ya`, `maima` = `mai+ma`).
        const bool is_clean_multi = !is_exact_slice && len >= 2 && span_exact_covered(i, i + len);

        // 2a. Accidental extra-key deletion (`niihao` -> `nihao`, `join` -> `jin`, `zzai` -> `zai`).
        // Never delete a character out of an already-exact syllable, and keep non-dup
        // deletion steeply penalized and scoped to the broken window.
        if (in_broken_window && !is_exact_slice && !is_clean_multi && len >= 3 &&
            len <= kMaxSyllableKeys + 1) {
          for (size_t k = 0; k < len; ++k) {
            const bool is_dup =
                (k > 0 && slice[k] == slice[k - 1]) || (k + 1 < len && slice[k] == slice[k + 1]);
            // Never delete a live trailing non-duplicate consonant (`duoc` -> `duo + c`,
            // `niyoutubezhanghaos` -> `ni youtube zhang hao + s`) or steal the first initial
            // of a trailing 2-initial abbreviation (`womenjs` -> `wo men + j + s`, never `wo menj(del j) + s`).
            if (is_trailing_two_abbrev && i + k == n - 2 && !is_dup) continue;
            if (i + k + 1 == n && !is_dup) {
              const auto* tail_node = trie.Walk(std::string_view(lower.data() + n - 1, 1));
              if (tail_node && !tail_node->abbrev_ids.empty()) continue;
            }
            // Never steal the non-duplicate opening letter of a following exact syllable
            // (e.g. `haoshis`: do not turn `hao + shi` into `haos(del s) + his`).
            if (k + 1 == len && !is_dup) {
              bool next_has_exact = false;
              for (const auto& ne : lat.edges[i + k]) {
                if (ne.is_exact) {
                  next_has_exact = true;
                  break;
                }
              }
              if (next_has_exact) continue;
            }
            buf.assign(slice.substr(0, k));
            buf.append(slice.substr(k + 1));
            const auto* node = trie.Walk(buf);
            if (!node || node->exact_ids.empty()) continue;
            const bool is_graze =
                !is_dup && (!lat.opening_initial || i + k > lat.opening_initial) &&
                ((k > 0 && is_qwerty_neighbor(slice[k], slice[k - 1])) ||
                            (k + 1 < len && is_qwerty_neighbor(slice[k], slice[k + 1])));
            const float del_pen = is_dup ? kPenaltyTypoDoubleTap : (is_graze ? 2.20f : 3.60f);
            for (uint16_t id : node->exact_ids) {
              LatticeEdge e;
              e.start = static_cast<uint16_t>(i);
              e.end = static_cast<uint16_t>(i + len);
              e.syllable_id = id;
              e.is_typo = true;
              e.penalty = del_pen;
              AddLatticeEdge(lat.edges[i], e);
            }
          }
        }

        if (len > kMaxSyllableKeys) continue;

        // 2d. Dropped-key / omission single-letter insertion inside broken spans
        // (`meiweti` -> `we` -> `wen`, `jintiantianqibcuo` -> `b` -> `bu`, `beijng` -> `jing`).
        if (in_broken_window && !is_exact_slice && !is_clean_multi && len >= 1 &&
            len <= kMaxSyllableKeys - 1 && (!fwd_exact[i] || !strict_reach[i + len])) {
          for (size_t k = 0; k <= len; ++k) {
            for (char ch = 'a'; ch <= 'z'; ++ch) {
              buf.assign(slice.substr(0, k));
              buf.push_back(ch);
              buf.append(slice.substr(k));
              const auto* node = trie.Walk(buf);
              if (!node || node->exact_ids.empty()) continue;
              for (uint16_t id : node->exact_ids) {
                LatticeEdge e;
                e.start = static_cast<uint16_t>(i);
                e.end = static_cast<uint16_t>(i + len);
                e.syllable_id = id;
                e.is_typo = true;
                e.penalty = (len == 1) ? 2.25f : 1.85f;
                AddLatticeEdge(lat.edges[i], e);
              }
            }
          }
        }

        if (len < 2) continue;

        // Skip blind swap/substitution typo rewrites over an already-exact syllable (`ye`,
        // `ma`, `ni`, `gai`, `guo`) unless a genuine near-edge touch slip (hypot >= 0.40)
        // occurred AND the neighbor is aligned with the touch vector (tc <= 0.45).
        // Prevents CSW sentences (`niyeyongclaudema`, `niyongchatgptbangnigaiguojianlima`)
        // from mutating valid Chinese syllables under realistic thumb-edge jitter.
        if (is_exact_slice) {
          bool has_edge_slip = false;
          for (size_t k = 0; k < len; ++k) {
            float dx = 0.0f, dy = 0.0f;
            if (LookupTouch(touch_trace, i + k, lower[i + k], dx, dy) &&
                (dx * dx + dy * dy) >= (0.46f * 0.46f)) {
              has_edge_slip = true;
              break;
            }
          }
          if (!has_edge_slip) continue;
        }
        const float exact_overwrite_pen = is_exact_slice ? 2.60f : 0.0f;

        // 2b. Adjacent-key transposition (`nihoa` -> `hao`, `nhiao` -> `ni`+`hao`).
        // Never transpose an already-exact syllable on touch edge-slip.
        if (!is_exact_slice) {
          for (size_t k = 0; k + 1 < len; ++k) {
            if (slice[k] == slice[k + 1]) continue;
            buf.assign(slice);
            std::swap(buf[k], buf[k + 1]);
            const auto* node = trie.Walk(buf);
            if (!node || node->exact_ids.empty()) continue;
            for (uint16_t id : node->exact_ids) {
              LatticeEdge e;
              e.start = static_cast<uint16_t>(i);
              e.end = static_cast<uint16_t>(i + len);
              e.syllable_id = id;
              e.is_typo = true;
              e.penalty = kPenaltyTypoSwap;
              AddLatticeEdge(lat.edges[i], e);
            }
          }
        }

        // 2c. Single-character QWERTY neighbor substitution (touch-offset weighted!).
        for (size_t k = 0; k < len; ++k) {
          const size_t pos = i + k;
          float dx = 0.0f, dy = 0.0f;
          const bool has_touch = LookupTouch(touch_trace, pos, lower[pos], dx, dy);
          if (is_exact_slice && (!has_touch || (dx * dx + dy * dy) < (0.46f * 0.46f))) {
            continue;
          }
          for (const auto& nb : GetQwertyNeighbors(slice[k])) {
            buf.assign(slice);
            buf[k] = nb.key;
            const auto* node = trie.Walk(buf);
            if (!node || node->exact_ids.empty()) continue;
            const float tc = TouchAdjustedNeighborCost(slice[k], nb.key, nb.dist, dx, dy);
            if (is_exact_slice && tc > 0.45f) continue;
            for (uint16_t id : node->exact_ids) {
              LatticeEdge e;
              e.start = static_cast<uint16_t>(i);
              e.end = static_cast<uint16_t>(i + len);
              e.syllable_id = id;
              e.is_typo = true;
              e.penalty = kPenaltyTypoSubBase + 0.55f * tc + exact_overwrite_pen;
              AddLatticeEdge(lat.edges[i], e);
            }
          }
        }
      }
    }
  }

  RecomputeReachability(lat, lower);

  // Fallback mid-sentence abbreviations with steep penalty ONLY when even Pass-2 typo
  // edges could not reach end (e.g. partial abbreviations mixed inside longer strings).
  if (opts.enable_abbrev && !strict_reach[0] && !looks_like_abbrev && !lat.can_reach_end[0]) {
    for (size_t i = 0; i < n; ++i) {
      if (lock_at_pos[i] >= 0 || lower[i] == '\'') continue;
      const size_t max_len = std::min<size_t>(2, n - i);
      for (size_t len = 1; len <= max_len; ++len) {
        if (span_touches_lock(i, i + len) || span_has_sep(i, i + len)) break;
        const bool at_seg_end = (i + len == n) || (lower[i + len] == '\'');
        if (at_seg_end) continue;
        const auto* node = trie.Walk(std::string_view(lower.data() + i, len));
        if (!node || node->abbrev_ids.empty()) continue;
        const size_t cap = std::min<size_t>(node->abbrev_ids.size(), 8);
        for (size_t k = 0; k < cap; ++k) {
          LatticeEdge e;
          e.start = static_cast<uint16_t>(i);
          e.end = static_cast<uint16_t>(i + len);
          e.syllable_id = node->abbrev_ids[k];
          e.is_abbrev = true;
          e.penalty = 3.85f + 0.01f * static_cast<float>(k);
          AddLatticeEdge(lat.edges[i], e);
        }
      }
    }
    RecomputeReachability(lat, lower);
  }
  return lat;
}

std::vector<RailOption> ComputeRailOptions(
    const SyllableLattice& lattice,
    size_t boundary_pos,
    size_t max_options,
    uint16_t top1_syllable_id,
    size_t shown_end) {
  std::vector<RailOption> out;
  if (boundary_pos >= lattice.length) return out;
  const auto& bucket = lattice.edges[boundary_pos];
  out.reserve(bucket.size());

  const bool single_trailing_key = (boundary_pos + 1 == lattice.length);
  const bool nine_key = lattice.mode == InputMode::kT9NineKey;
  // Only hide a single vowel or initial if a longer alternative can
  // actually complete the rest of the input. A typo can leave just one path.
  const auto& reachable = lattice.strict_can_reach_end[boundary_pos]
                              ? lattice.strict_can_reach_end
                              : lattice.can_reach_end;
  auto selectable = [&](const LatticeEdge& e) {
    // Reachability at a separator already includes the following segment.
    // A mixed candidate can complete the suffix via the English dictionary.
    // The pinyin-only reachability table cannot see that continuation.
    const bool displayed = nine_key && e.is_exact && e.syllable_id == top1_syllable_id;
    return !e.is_typo && (displayed || !reachable[boundary_pos] || reachable[e.end]);
  };
  bool only_initials = nine_key;
  bool has_multi_exact = false;
  if (nine_key) {
    for (const auto& e : bucket) {
      if (!selectable(e) || e.is_abbrev) continue;
      only_initials = false;
      if (e.is_exact && e.end - e.start >= 2) {
        has_multi_exact = true;
        break;
      }
    }
  }
  for (const auto& e : bucket) {
    if (!selectable(e)) continue;
    if (e.is_abbrev && !single_trailing_key && !only_initials) continue;
    const std::string_view sp = SyllableSpelling(lattice.mode, e.syllable_id);
    if (!IsJyutpingMode(lattice.mode)) {
      if (IsMandarinRailJunk(sp)) continue;
      if (lattice.mode == InputMode::kT9NineKey && has_multi_exact &&
          (e.end - e.start) == 1 && (sp == "o" || sp == "e")) {
        continue;
      }
    }
    RailOption opt;
    opt.syllable_id = e.syllable_id;
    opt.spelling = std::string(sp);
    opt.span_start = e.start;
    opt.span_end = e.end;
    opt.is_exact = e.is_exact;
    opt.is_fuzzy = e.is_fuzzy;
    opt.common_rank = SyllableCommonRank(lattice.mode, e.syllable_id);
    out.push_back(std::move(opt));
  }

  // Ranking priority:
  //   1. Winning top-1 candidate's syllable at this boundary FIRST (rail agrees with #0).
  //   2. Exact > Fuzzy > Prefix/Abbrev.
  //   3. Longer covering span FIRST for exact/fuzzy matches (e.g. `zhong` 0..5 before `yi` 0..2,
  //      `zheng` 3..8 before `yi` 3..5, `hen/gen` 0..3 before `ge/he` 0..2, `chi` 0..3 before `bi`).
  //   4. Corpus frequency (`common_rank`).
  std::sort(out.begin(), out.end(), [top1_syllable_id, shown_end](const RailOption& a, const RailOption& b) {
    const bool a_top = (top1_syllable_id != kInvalidSyllableId && a.syllable_id == top1_syllable_id);
    const bool b_top = (top1_syllable_id != kInvalidSyllableId && b.syllable_id == top1_syllable_id);
    if (a_top != b_top) return a_top > b_top;
    // When ren is displayed as reng, its last key belongs to this selection.
    const bool shown_a = a.is_fuzzy && a.span_end == shown_end;
    const bool shown_b = b.is_fuzzy && b.span_end == shown_end;
    if (a_top && shown_a != shown_b) return shown_a;
    if (a.is_exact != b.is_exact) return a.is_exact > b.is_exact;
    if (a.is_fuzzy != b.is_fuzzy) return a.is_fuzzy < b.is_fuzzy;
    const uint16_t a_span = static_cast<uint16_t>(a.span_end - a.span_start);
    const uint16_t b_span = static_cast<uint16_t>(b.span_end - b.span_start);
    if (a_span != b_span) return a_span > b_span;
    if (a.common_rank != b.common_rank) return a.common_rank < b.common_rank;
    return a.spelling < b.spelling;
  });

  // Single trailing digit (e.g. bare `2` or `4`): show at most 6 clean top syllables.
  const size_t effective_cap =
      (single_trailing_key && lattice.mode == InputMode::kT9NineKey)
          ? std::min<size_t>(max_options, 6)
          : max_options;

  // Deduplicate by syllable_id preserving highest-priority entry.
  std::vector<RailOption> dedup;
  dedup.reserve(std::min(out.size(), effective_cap));
  for (auto& opt : out) {
    bool seen = false;
    for (const auto& prev : dedup) {
      if (prev.syllable_id == opt.syllable_id) {
        seen = true;
        break;
      }
    }
    if (!seen) {
      dedup.push_back(std::move(opt));
      if (dedup.size() >= effective_cap) break;
    }
  }
  return dedup;
}

}  // namespace songyan::ime
