#pragma once

#include "ctc_search.h"

#include <cstring>
#include <string>
#include <string_view>

namespace songyan::mobile::ctc {

// The first pass can express the same value as digits. Change only the
// spelling of an entire number on which both passes agree.
inline std::string written_number(std::string_view draft, std::string_view revised) {
  constexpr std::string_view digits = "0123456789";
  const auto begin = draft.find_first_of(digits);
  if (begin == std::string_view::npos) return std::string(revised);
  const auto end = draft.find_first_not_of(digits,begin);
  const auto value = draft.substr(begin,end-begin);
  if (value.size() < 2 || value.size() > 24 ||
      (end != std::string_view::npos && draft.find_first_of(digits,end) != std::string_view::npos))
    return std::string(revised);

  constexpr std::string_view han[] = {"零","一","二","三","四","五","六","七","八","九"};
  constexpr std::string_view units[] = {"","十","百","千"};
  std::string spoken, year, quantity;
  bool gap = false;
  for (size_t i = 0; i < value.size(); ++i) {
    const auto digit = value[i]-'0';
    spoken += han[digit];
    year += digit ? han[digit] : "〇";
    if (value.size() > 4 || value.front() == '0') continue;
    const auto place = value.size()-1-i;
    if (!digit) {
      gap = true;
      continue;
    }
    if (gap) quantity += han[0];
    if (i || digit != 1 || place != 1) quantity += han[digit];
    quantity += units[place];
    gap = false;
  }
  auto numeric = [](std::string_view s) {
    constexpr std::string_view marks = "零〇一二三四五六七八九十百千万亿两点";
    return s.size() == 3 && marks.find(s) != std::string_view::npos;
  };
  for (const auto* variant : {&spoken,&year,&quantity}) {
    if (variant->empty()) continue;
    auto pos = revised.find(*variant);
    if (pos == std::string_view::npos) continue;
    auto next = pos+variant->size();
    if ((pos >= 3 && numeric(revised.substr(pos-3,3))) || numeric(revised.substr(next,3)) ||
        revised.find(*variant,next) != std::string_view::npos) continue;
    return std::string(revised).replace(pos,variant->size(),value);
  }
  return std::string(revised);
}

struct Choice {
  std::string text;
  float score;
  const Tokens* path;
};

struct WordTable {
  // Both spans point into the audio file. One byte per entry holds the scaled
  // log frequency, followed by the spelling without a trailing delimiter.
  std::span<const uint32_t> offsets;
  std::string_view data;
  float reward = 0.f, penalty = 0.f;

  std::string_view word(size_t i) const {
    return data.substr(offsets[i]+1, offsets[i+1]-offsets[i]-1);
  }

  bool valid() const {
    if (offsets.size() < 2 || offsets.front() || offsets.back() != data.size() ||
        !std::isfinite(reward) || !std::isfinite(penalty) || reward < 0 || penalty < 0) return false;
    for (size_t i = 0; i+1 < offsets.size(); ++i) {
      if (offsets[i+1] > data.size() || offsets[i+1] <= offsets[i] || offsets[i+1]-offsets[i] < 2)
        return false;
      if (i && word(i-1) >= word(i)) return false;
    }
    return true;
  }

  float score(std::string_view token) const {
    const auto first = token.find_first_not_of('\'');
    if (first == std::string_view::npos) return 0.f;
    token = token.substr(first, token.find_last_not_of('\'') - first + 1);
    size_t lo = 0, hi = offsets.size()-1;
    while (lo < hi) {
      const size_t i = lo + (hi-lo)/2;
      const int cmp = token.compare(word(i));
      if (!cmp) return reward*(static_cast<uint8_t>(data[offsets[i]])/255.f);
      if (cmp < 0) hi = i;
      else lo = i+1;
    }
    return -penalty;
  }

  float advance(std::string& partial, std::string_view text) const {
    float value = 0.f;
    for (unsigned char ch : text) {
      if (ch >= 'A' && ch <= 'Z') ch += 'a'-'A';
      if ((ch >= 'a' && ch <= 'z') || ch == '\'') partial.push_back(char(ch));
      else if (!partial.empty()) {
        value += score(partial);
        partial.clear();
      }
    }
    return value;
  }

  static std::string structure(std::string_view text) {
    std::string shape;
    bool english = false;
    for (unsigned char ch : text) {
      if (ch == ' ') continue;
      const bool letter = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '\'';
      if (!letter) shape.push_back(char(ch));
      else if (!english) shape.push_back('\0');
      english = letter;
    }
    return shape;
  }

  std::vector<size_t> choose(const std::vector<std::vector<Choice>>& chunks) const {
    struct Edge { size_t parent, index; };
    struct State { std::string pending; float value; Edge link; };
    constexpr size_t width = 48;
    std::vector<State> beam(1), next;
    std::vector<Edge> nodes(1);
    std::unordered_map<std::string, size_t> by_word;
    std::vector<size_t> eligible;
    for (const auto& row : chunks) {
      // Word counts can refine spelling inside a switch. The acoustic model
      // and keyboard still decide where the language changes.
      const auto head = std::max_element(row.begin(), row.end(), [](const Choice& a, const Choice& b) {
        return a.score < b.score;
      });
      const auto shape = structure(head->text);
      eligible.clear();
      eligible.push_back(size_t(head-row.begin()));
      for (size_t i = 0; i < row.size(); ++i) {
        if (&row[i] != &*head && row[i].score >= head->score-8.f && structure(row[i].text) == shape)
          eligible.push_back(i);
      }
      next.clear();
      by_word.clear();
      // A word can straddle several acoustic blocks. Histories ending with the
      // same unfinished word have the same possible future contributions.
      for (size_t k = 0; k < beam.size(); ++k) {
        for (size_t i : eligible) {
          std::string pending = beam[k].pending;
          const float value = beam[k].value + (row[i].score-head->score) + advance(pending, row[i].text);
          const auto [pos, fresh] = by_word.emplace(pending, next.size());
          const Edge link{nodes.size()-beam.size()+k, i};
          if (fresh) next.push_back({std::move(pending), value, link});
          else if (value > next[pos->second].value) {
            next[pos->second].value = value;
            next[pos->second].link = link;
          }
        }
      }
      if (next.size() > width) {
        std::stable_sort(next.begin(), next.end(), [](const State& a, const State& b) {
          return a.value > b.value;
        });
        next.resize(width);
      }
      for (const auto& item : next) nodes.push_back(item.link);
      beam.swap(next);
    }
    for (auto& item : beam) item.value += score(item.pending);
    const auto best = std::max_element(beam.begin(), beam.end(), [](const State& a, const State& b) {
      return a.value < b.value;
    });
    size_t link = nodes.size()-beam.size()+size_t(best-beam.begin());
    std::vector<size_t> result(chunks.size());
    for (size_t t = result.size(); t; --t) {
      result[t-1] = nodes[link].index;
      link = nodes[link].parent;
    }
    return result;
  }
};

// Keep complete foreign words between matching Han anchors. Single letters
// have weak support on a Mandarin passage and can also be spoken initials.
inline std::string keep_words(const std::string& draft, const std::string& revised,
                              bool keep_numbers, bool review_initials) {
  auto anchors = [](const std::string& s) {
    std::vector<size_t> at;
    for (size_t i = 0; i+2 < s.size(); ++i) {
      auto b = uint8_t(s[i]);
      if (b < 0xe3 || b > 0xe9) continue;
      auto cp = ((b&15)<<12) | ((s[i+1]&63)<<6) | (s[i+2]&63);
      if (cp >= 0x3400 && cp <= 0x9fff) at.push_back(i);
    }
    return at;
  };
  auto x = anchors(draft), y = anchors(revised);
  const size_t n = x.size(), m = y.size();
  if (!n || !m || std::max(n,m) > 768) return {};
  std::vector<uint16_t> table((n+1)*(m+1));
  auto length = [&](size_t i, size_t j) -> uint16_t& { return table[i*(m+1)+j]; };
  auto same = [&](size_t i, size_t j) { return !std::memcmp(draft.data()+x[i-1], revised.data()+y[j-1], 3); };
  for (size_t i = 1; i <= n; ++i)
    for (size_t j = 1; j <= m; ++j)
      length(i,j) = same(i,j) ? length(i-1,j-1)+1 : std::max(length(i-1,j),length(i,j-1));
  std::vector<std::pair<size_t,size_t>> pairs{{draft.size(),revised.size()}};
  for (size_t i = n, j = m; i && j;) {
    if (same(i,j)) {
      pairs.emplace_back(x[--i],y[--j]);
    } else if (length(i-1,j) >= length(i,j-1)) --i;
    else --j;
  }
  auto lock = [review_initials](std::string_view before, std::string_view after) {
    constexpr std::string_view letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    auto pos = before.find_first_of(letters);
    if (!review_initials || pos == std::string_view::npos)
      return pos != std::string_view::npos || after.find_first_of(letters) != std::string_view::npos;
    while (pos != std::string_view::npos) {
      auto end = before.find_first_not_of(letters, pos);
      auto word = before.substr(pos, end-pos);
      if (word.size() >= 3 && after.find(word) == std::string_view::npos) return true;
      pos = before.find_first_of(letters, end);
    }
    return false;
  };
  std::string text;
  size_t i = 0, j = 0;
  for (auto it = pairs.rbegin(); it != pairs.rend(); ++it) {
    auto [a,b] = *it;
    auto before = std::string_view(draft).substr(i,a-i);
    auto after = std::string_view(revised).substr(j,b-j);
    if (lock(before,after)) text += before;
    else if (keep_numbers) text += written_number(before,after);
    else text += after;
    if (b != revised.size()) text.append(revised,b,3);
    i = a+3;
    j = b+3;
  }
  if (size_t(3)*length(n,m) < 2*std::max(n,anchors(text).size())) return {};
  return text;
}

}  // namespace songyan::mobile::ctc
