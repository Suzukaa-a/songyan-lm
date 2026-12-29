#pragma once

#include "ctc_search.h"

namespace songyan::mobile::ctc {

// In a long recording every voiced window has to agree on the language.
// The independent reader then verifies the language again in each window.
inline bool mandarin_window(const std::array<float,4>& style, bool multi_review) {
  return style[0] + style[1] > (multi_review ? .8f : .9f);
}

// A few Latin letters need not block review of the surrounding Mandarin.
// The bilingual pass retains the spelling of foreign words after alignment.
inline bool mandarin_with_acronyms(const std::array<float,4>& style, uint32_t han,
                                   uint32_t latin, bool long_form, bool multi_review = false) {
  return long_form && mandarin_window(style, multi_review) && latin && 25*latin <= 4*han;
}

struct ReadingConfidence {
  float margin = 0.f, ambiguous = 0.f;
  uint32_t count = 0;

  void add(float gap, float weak, uint32_t tokens) {
    margin += gap*tokens;
    ambiguous += weak*tokens;
    count += tokens;
  }
  bool clear() const { return margin >= 6.f*count && ambiguous < .2f*count; }
};

struct Span { uint32_t first, end; };

inline float relative(const Frame& frame, uint32_t id) {
  const float best = std::max(frame.weights[0], frame.blank);
  if (!id) return frame.blank-best;
  for (size_t i = 0; i < frame.ids.size(); ++i)
    if (frame.ids[i] == id) return frame.weights[i]-best;
  return -INFINITY;
}

// With trace, recover the winning alignment of a decoded path. Without it,
// marginalize all timings of a caller-supplied phrase in the same interval.
template<class Emission>
inline float aligned_score(size_t length, std::span<const uint32_t> ids,
                           Emission emission, std::vector<Span>* trace = nullptr) {
  if (ids.size() > length) return -INFINITY;
  const size_t n = ids.size()*2+1;
  std::vector<float> prev(n, -INFINITY), curr(n);
  std::vector<uint8_t> pred(trace ? length*n : 0);
  prev[0] = 0.f;
  for (size_t t = 0; t < length; ++t) {
    for (size_t j = 0; j < n; ++j) {
      uint32_t id = (j & 1) ? ids[j/2] : 0;
      float score = prev[j];
      auto step = [&](uint8_t k) {
        if (!trace) score = logadd(score, prev[j-k]);
        else if (prev[j-k] > score) {
          pred[t*n+j] = k;
          score = prev[j-k];
        }
      };
      if (j) step(1);
      if (id && j >= 3 && id != ids[j/2-1]) step(2);
      curr[j] = score+emission(t, id);
    }
    prev.swap(curr);
  }
  if (ids.empty()) return prev[0];
  if (!trace) return logadd(prev[n-1], prev[n-2]);
  auto j = prev[n-2] > prev[n-1] ? n-2 : n-1;
  const float score = prev[j];
  if (!std::isfinite(score)) return score;
  trace->assign(ids.size(), Span{uint32_t(length), 0});
  for (size_t t = length; t--;) {
    if (j & 1) {
      auto& range = (*trace)[j/2];
      range.first = uint32_t(t);
      if (!range.end) range.end = uint32_t(t)+1;
    }
    j -= pred[t*n+j];
  }
  return score;
}

inline float support(std::span<const Frame> frames, std::span<const uint32_t> ids,
                     std::vector<Span>* trace = nullptr) {
  return aligned_score(frames.size(), ids, [&](size_t t, uint32_t id) {
    return relative(frames[t], id);
  }, trace);
}

inline bool plausible(std::span<const Frame> frames, std::span<const Span> trace,
                      size_t first, size_t end, const Tokens& proposed, float max_penalty) {
  if (first >= end || end > trace.size() || proposed.empty()) return false;
  auto start = trace[first].first;
  auto limit = trace[end-1].end;
  // Two frames cover 120 ms. Never take frames occupied by adjacent words.
  start = std::max(start > 2 ? start-2 : 0u, first ? trace[first-1].end : 0u);
  limit = std::min(limit+2, end < trace.size() ? trace[end].first : uint32_t(frames.size()));
  return support(frames.subspan(start, limit-start), proposed) >= -max_penalty*proposed.size();
}
}  // namespace songyan::mobile::ctc
