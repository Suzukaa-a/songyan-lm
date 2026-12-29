#pragma once

#include "mobile_internal.h"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

struct sym_readings {
  int layout;
  std::vector<uint32_t> offsets, indices;
  std::vector<std::string> codes;
};

namespace songyan::mobile {
constexpr size_t max_keys = 128;

// Costs are in twentieths of a single missed keystroke. A distant substitution
// costs 1.65, matching the QWERTY distance used to rank dictionary proposals.
inline int16_t key_cost(unsigned a, unsigned b) {
  struct Position { int x, y; };
  static constexpr auto xy = [] {
    const char* rows[] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
    const int offset[] = {0, 7, 17};
    std::array<Position, 26> pos{};
    for (int r = 0; r < 3; ++r)
      for (int j = 0; rows[r][j]; ++j)
        pos[rows[r][j]-'a'] = {offset[r]+j*20, r*20};
    return pos;
  }();
  const auto p = xy[a-'a'], q = xy[b-'a'];
  int dx = p.x-q.x, dy = p.y-q.y;
  return a == b ? 0 : dx*dx + dy*dy <= 625 ? 20 : 33;
}

// A partial word reserves all its keys up front, even when only the first
// character has reached the language model.
struct WordArc {
  uint32_t pos, cost;
  std::string_view remaining;
  float score;
  float lookahead = 0.f;
};

using KeyHint = std::function<float(uint32_t,uint32_t,std::string_view)>;

struct SpellingGraph {
  std::vector<std::vector<WordArc>> next;
  std::vector<std::array<float, 3>> suffix;
  // Graph arcs are stable once the backward pass starts.
  std::vector<std::array<const WordArc*, 3>> best;

  // A distant substitution costs 33. It leaves less than one edit, just like two ordinary edits.
  static unsigned bucket(unsigned cost) { return cost == 0 ? 0 : cost == 20 ? 1 : 2; }
  float bound(uint32_t pos, unsigned cost) const { return suffix[pos][bucket(cost)]; }
  int build(const sym_spelling* index, int layout, std::string_view keys, bool remember = false,
            const KeyHint& hint = {});
};

struct KeyRow {
  static constexpr int16_t infinity = 30000;
  int16_t distance[max_keys + 1];
  // The cost of completing a swap depends on the preceding letter. Keep
  // its best compatible cost across readings, even at syllable boundaries.
  int16_t swap[max_keys + 1];
  int16_t best;
};

struct KeySearch {
  const sym_readings& table;
  std::string_view keys;
  float cost;
  std::vector<int16_t> cache;
  int16_t change[26][max_keys + 1];
  KeyRow live[4]{}, next[4]{};

  KeySearch(const sym_readings& t, std::string_view input, float penalty)
      : table(t), keys(input), cost(penalty), cache(t.codes.size()) {
    for (int i = 0; i < 26; ++i)
      for (size_t j = 1; j <= keys.size(); ++j)
        change[i][j] = key_cost('a'+i, keys[j-1]);
    live[0].best = 0;
    for (size_t j = 0; j <= keys.size(); ++j) {
      live[0].distance[j] = int16_t(j*20);
      live[0].swap[j] = KeyRow::infinity;
    }
  }

  void extend(const KeyRow& prefix, std::string_view code, KeyRow& result) const {
    KeyRow tmp;
    auto* cur = &result;
    const auto* prev = &prefix;
    if (code.size() % 2 == 0) cur = &tmp;
    for (char ch : code) {
      const auto* sub = change[ch-'a'];
      cur->best = cur->distance[0] = prev->distance[0]+20;
      cur->swap[0] = cur->swap[1] = KeyRow::infinity;
      for (size_t j = 1; j <= keys.size(); ++j) {
        int d = std::min({prev->distance[j]+20, cur->distance[j-1]+20,
                          prev->distance[j-1]+sub[j]});
        if (j >= 2) {
          if (ch == keys[j-2]) d = std::min(d, int(prev->swap[j]));
          cur->swap[j] = ch == keys[j-1] ? prev->distance[j-2]+20 : KeyRow::infinity;
        }
        cur->distance[j] = int16_t(d);
        cur->best = std::min(cur->best, cur->distance[j]);
      }
      prev = cur;
      cur = cur == &tmp ? &result : &tmp;
    }
  }

  void begin_parent() { std::fill(cache.begin(), cache.end(), -1); }

  float penalty(uint32_t parent, uint32_t token) {
    const auto& row = live[parent];
    int16_t best = token == 2 ? row.distance[keys.size()] : KeyRow::infinity;
    for (uint32_t k = table.offsets[token]; k < table.offsets[token+1]; ++k) {
      uint32_t i = table.indices[k];
      if (cache[i] < 0) {
        KeyRow tmp;
        extend(row, table.codes[i], tmp);
        cache[i] = tmp.best;
      }
      best = std::min(best, cache[i]);
    }
    // Extending an output cannot lower its minimum prefix cost. A transposition
    // can at most tie the deletion of the preceding key. Charge only the delta.
    return best == KeyRow::infinity ? INFINITY : cost*(best-row.best)/20.f;
  }

  void advance(uint32_t slot, uint32_t parent, uint32_t token) {
    KeyRow& merged = next[slot];
    auto first = table.offsets[token];
    extend(live[parent], table.codes[table.indices[first]], merged);
    for (uint32_t k = first+1; k < table.offsets[token+1]; ++k) {
      KeyRow other;
      extend(live[parent], table.codes[table.indices[k]], other);
      merged.best = std::min(merged.best, other.best);
      for (size_t j = 0; j <= keys.size(); ++j) {
        merged.distance[j] = std::min(merged.distance[j], other.distance[j]);
        merged.swap[j] = std::min(merged.swap[j], other.swap[j]);
      }
    }
  }
};
}  // namespace songyan::mobile
