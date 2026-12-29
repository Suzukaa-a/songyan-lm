#pragma once

#include "ctc_evidence.h"

namespace songyan::mobile::ctc {

// Equal characters anchor independent spelling decisions. Both ends are
// exclusive, including for a deletion or a zero-width insertion.
struct Difference {
  uint32_t a, b, x, y;
  uint32_t width() const { return std::max(b-a, y-x); }
};

inline std::vector<Difference> differences(const Tokens& draft, const Tokens& reading) {
  const auto n = uint32_t(draft.size()), m = uint32_t(reading.size());
  std::vector<uint32_t> costs((n+1)*(m+1));
  auto cell = [&](uint32_t i, uint32_t j) -> uint32_t& { return costs[i*(m+1)+j]; };
  for (uint32_t i = 0; i <= n; ++i) cell(i,0) = i;
  for (uint32_t j = 0; j <= m; ++j) cell(0,j) = j;
  for (uint32_t i = 1; i <= n; ++i)
    for (uint32_t j = 1; j <= m; ++j)
      cell(i,j) = std::min({cell(i-1,j-1) + (draft[i-1] != reading[j-1]),
                            cell(i-1,j)+1, cell(i,j-1)+1});
  std::vector<Difference> spans;
  uint32_t i = n, j = m, a = n, b = m;
  while (i || j) {
    if (i && j && cell(i,j) == cell(i-1,j-1) + (draft[i-1] != reading[j-1])) {
      if (draft[i-1] == reading[j-1]) {
        if (i != a || j != b) spans.push_back({i,a,j,b});
        a = i-1;
        b = j-1;
      }
      --i;
      --j;
    } else if (i && cell(i,j) == cell(i-1,j)+1) {
      --i;
    } else {
      --j;
    }
  }
  if (a || b) spans.push_back({0,a,0,b});
  std::reverse(spans.begin(),spans.end());
  return spans;
}

// Reapply edits to the original token stream. The alignment only saw Han
// characters, so byte offsets or raw token indices would lose punctuation.
inline Tokens combine(const Tokens& draft, const Tokens& rendered, std::span<const uint32_t> at,
                      std::span<const Difference> spans, std::span<const uint8_t> use_reader) {
  if (std::none_of(use_reader.begin(),use_reader.end(),[](uint8_t yes) { return yes; })) return draft;
  Tokens output;
  size_t next = 0;
  for (size_t i = 0; i < spans.size(); ++i) {
    if (use_reader[i]) continue;
    const auto [a,b,x,y] = spans[i];
    const size_t begin = x == at.size() ? at.back()+1 : at[x];
    output.insert(output.end(),rendered.begin()+next,rendered.begin()+begin);
    output.insert(output.end(),draft.begin()+a,draft.begin()+b);
    next = x == y ? begin : at[y-1]+1;
  }
  output.insert(output.end(),rendered.begin()+next,rendered.end());
  return output;
}

struct SpellingChoice {
  static constexpr size_t ACOUSTIC = 35, COUNT = ACOUSTIC+18;
  using Features = std::array<float,COUNT>;
  struct Tree {
    std::array<uint32_t,3> feature;
    std::array<float,3> threshold;
    std::array<float,4> leaf;
    float value(const Features& v) const {
      const size_t side = v[feature[0]] > threshold[0];
      const size_t child = side+1;
      return leaf[2*side + (v[feature[child]] > threshold[child])];
    }
  };
  using Forest = std::array<Tree,64>;
  float bias;
  Features center, inverse, slope;
  bool needs_keyboard() const {
    return std::any_of(slope.begin()+ACOUSTIC, slope.end(), [](float v) { return v != 0; });
  }
  bool prefer_reading(const Features& values, const Forest* forest) const {
    float score = bias;
    for (size_t i = 0; i < COUNT; ++i)
      score += slope[i]*std::clamp((values[i]-center[i])*inverse[i],-5.f,5.f);
    if (forest)
      for (const auto& tree : *forest) score += tree.value(values);
    return score > 0;
  }
};

inline float local_support(std::span<const Frame> frames, std::span<const uint32_t> tokens) {
  // A token outside the top eight has censored support, not zero probability.
  return aligned_score(frames.size(),tokens,[&](size_t t, uint32_t id) {
    return std::max(-12.f, relative(frames[t],id));
  });
}

inline std::array<float,10> frame_evidence(std::span<const Frame> frames, std::span<const Span> trace,
                                          const Tokens& draft, const Tokens& reading, Difference change) {
  std::array<float,10> stats{};
  if (trace.empty()) return stats;
  auto& [aligned,duration,count,low,weak,uncertain,mean,score,delta,per_word] = stats;
  aligned = 1;
  const auto [a,b,x,y] = change;
  size_t start = a ? trace[a-1].end : 0;
  size_t end = b < trace.size() ? trace[b].first : frames.size();
  if (start < end) {
    const auto local = frames.subspan(start,end-start);
    score = std::clamp(local_support(local,std::span(draft).subspan(a,b-a)),-40.f,20.f);
    delta = std::clamp(local_support(local,std::span(reading).subspan(x,y-x))-score,-60.f,60.f);
    duration = float(local.size());
    low = weak = 20;
    for (const auto& row : local) {
      float confidence = std::min(20.f,std::abs(row.blank));
      low = std::min(low,confidence);
      if (row.blank >= 0) continue;
      float margin = std::min(confidence,-row.weights[1]);
      weak = std::min(weak,margin);
      mean += margin;
      uncertain += margin < 1.f;
      ++count;
    }
    if (!count) weak = 0;
    else mean /= count;
  } else if (x < y) {
    delta = -60;
  }
  per_word = delta/change.width();
  return stats;
}

}  // namespace songyan::mobile::ctc
