// Original Songyan implementation; GPL-3.0-only (see repository LICENSE).
// Pluggable input-mode frontends (26-key Full Pinyin, 6 Double Pinyin layouts,
// 9-key T9, Cantonese Jyutping) projecting onto ONE unified SyllableLattice DAG.
#ifndef SONGYAN_IME_LATTICE_H_
#define SONGYAN_IME_LATTICE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "songyan_ime_syllables.h"

namespace songyan::ime {

struct TouchOffset {
  uint16_t pos = 0;
  char key = '\0';
  float dx = 0.0f;
  float dy = 0.0f;
};

struct PrefixLock {
  uint16_t start = 0;
  uint16_t end = 0;
  uint16_t syllable_id = kInvalidSyllableId;
  std::string spelling;
};

struct LatticeEdge {
  uint16_t start = 0;
  uint16_t end = 0;
  uint16_t syllable_id = 0;
  bool is_exact = false;
  bool is_abbrev = false;
  bool is_prefix = false;
  bool is_fuzzy = false;
  bool is_typo = false;
  float penalty = 0.0f;
};

struct FuzzyReading {
  std::string spelling;
  uint16_t id;
  uint32_t flags;
};

const std::vector<FuzzyReading>& LookupFuzzyReadings(
    const std::string& code, InputMode mode,
    DoublePinyinLayout layout = DoublePinyinLayout::kXiaohe);

struct RailOption {
  uint16_t syllable_id = 0;
  std::string spelling;
  uint16_t span_start = 0;
  uint16_t span_end = 0;
  bool is_exact = false;
  bool is_fuzzy = false;
  uint16_t common_rank = 0;
};

struct SyllableLattice {
  InputMode mode = InputMode::kPinyin26;
  size_t length = 0;
  std::vector<std::vector<LatticeEdge>> edges;  // Indexed by start offset [0..length).
  std::vector<bool> can_reach_end;              // Backward reachability [0..length].
  std::vector<bool> strict_can_reach_end;       // Reachability without mid-word abbrev/typo.
  std::vector<bool> separator_after;            // True if raw_input[pos] is '\''.
  bool is_jianpin_abbrev = false;
  size_t opening_initial = 0;  // Keys of a lone initial before fully spelled syllables, or 0.
};

struct FrontendOptions {
  InputMode mode = InputMode::kPinyin26;
  DoublePinyinLayout dp_layout = DoublePinyinLayout::kXiaohe;
  uint32_t fuzzy_flags = kFuzzyNone;
  bool enable_typo = true;
  bool enable_abbrev = true;
  bool enable_jyutping_forgiving = true;
};

// Builds a unified SyllableLattice DAG from raw_input under any of the 4 modes.
// Honors explicit '\'' syllable boundaries, chained PrefixLocks, fuzzy presets,
// initial abbreviations, and QWERTY spatial typo edges.
SyllableLattice BuildSyllableLattice(
    std::string_view raw_input,
    const FrontendOptions& opts,
    const std::vector<PrefixLock>& locks,
    const std::vector<TouchOffset>& touch_trace);

// Computes ranked left-rail syllable options at `boundary_pos` (used by 9-key
// T9 left rail and 26-key syllable disambiguation rail). When `top1_syllable_id`
// is valid, that syllable is pinned to slot #0 so the rail agrees with candidate #0.
std::vector<RailOption> ComputeRailOptions(
    const SyllableLattice& lattice,
    size_t boundary_pos,
    size_t max_options = 24,
    uint16_t top1_syllable_id = kInvalidSyllableId,
    size_t shown_end = 0);

// Checks whether a 26-key / Jyutping / Double Pinyin raw key is accepted by mode.
bool IsModeInputKey(char ch, InputMode mode, DoublePinyinLayout dp_layout);

}  // namespace songyan::ime

#endif  // SONGYAN_IME_LATTICE_H_
