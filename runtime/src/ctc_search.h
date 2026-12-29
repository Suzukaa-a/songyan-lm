#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace songyan::mobile::ctc {

struct Frame {
  float blank;
  std::array<uint32_t, 8> ids;
  std::array<float, 8> weights;
};

using Tokens = std::vector<uint32_t>;
struct Path {
  Tokens tokens;
  float score;
};

inline float logadd(float a, float b) {
  if (a == -INFINITY) return b;
  if (b == -INFINITY) return a;
  return std::max(a, b) + std::log1p(std::exp(-std::abs(a-b)));
}

inline std::vector<Path> search(std::span<const Frame> frames, uint32_t width) {
  // Intern prefixes. Paths that differ only in the timing of a blank share a node.
  struct Node { uint32_t parent, token; };
  struct State {
    uint32_t node;
    float blank = -INFINITY, word = -INFINITY, total = -INFINITY;
  };
  std::vector<Node> nodes{{0, 0}};
  std::unordered_map<uint64_t, uint32_t> edges;
  std::vector<State> active{{0, 0.f, -INFINITY, 0.f}}, next;
  std::vector<int> slot(1, -1);
  auto state = [&](uint32_t id) -> State& {
    int& i = slot[id];
    if (i < 0) { i = int(next.size()); next.push_back({id}); }
    return next[size_t(i)];
  };
  for (const auto& frame : frames) {
    next.clear();
    for (const auto& path : active) {
      state(path.node).blank = path.total + frame.blank;
      for (size_t j = 0; j < frame.ids.size(); ++j) {
        const uint32_t token = frame.ids[j];
        const float p = frame.weights[j];
        if (p == -INFINITY) continue;
        const bool repeated = path.node && nodes[path.node].token == token;
        if (repeated) {
          auto& same = state(path.node);
          same.word = logadd(same.word, path.word+p);
        }
        const float score = (repeated ? path.blank : path.total) + p;
        if (score == -INFINITY) continue;
        const uint64_t edge = (uint64_t(path.node) << 32) | token;
        auto [it, fresh] = edges.try_emplace(edge, uint32_t(nodes.size()));
        if (fresh) {
          nodes.push_back({path.node, token});
          slot.push_back(-1);
        }
        auto& child = state(it->second);
        child.word = logadd(child.word, score);
      }
    }
    for (auto& item : next) {
      slot[item.node] = -1;
      item.total = logadd(item.blank, item.word);
    }
    const auto n = std::min<size_t>(width, next.size());
    std::partial_sort(next.begin(), next.begin()+n, next.end(), [](const State& a, const State& b) {
      return a.total != b.total ? a.total > b.total : a.node < b.node;
    });
    next.resize(n);
    active.swap(next);
  }
  std::vector<Path> result;
  for (const auto& path : active) {
    if (path.total == -INFINITY) continue;
    Tokens ids;
    for (auto id = path.node; id; id = nodes[id].parent) ids.push_back(nodes[id].token);
    std::reverse(ids.begin(), ids.end());
    result.push_back({std::move(ids), path.total});
  }
  return result;
}

// Suppress tiny probabilities only for search. The acoustic normalizer and the
// final two-view alignment both use the unmodified frame values.
inline std::vector<Path> review_paths(std::vector<Frame> peaks, uint32_t width) {
  for (auto& f : peaks) {
    for (auto& p : f.weights) if (f.blank > 8.f || p < -8.f) p = -INFINITY;
  }
  return search(peaks, width);
}

inline float path_cost(std::span<const Frame> frames, const Path& hyp) {
  // Nonblank scores are relative to the strongest nonblank symbol.
  double z = 0;
  for (const auto& frame : frames) {
    const float peak = std::max(0.f, frame.blank);
    float sum = std::exp(frame.blank-peak);
    for (float score : frame.weights) sum += std::exp(score-peak);
    z += peak + std::log(sum);
  }
  return float((z-hyp.score)/std::max<size_t>(1, hyp.tokens.size()));
}

// Adjacent windows use the same 60 ms frame clock. Select one seam for the
// entire overlap so a delayed emission cannot be counted in both windows.
inline void join_window(std::vector<Frame>& first, std::span<const Frame> next, size_t overlap) {
  if (!overlap) {
    first.insert(first.end(), next.begin(), next.end());
    return;
  }
  const size_t start = first.size()-overlap;
  size_t seam = overlap/2;
  float best = -INFINITY;
  for (size_t i = overlap/4; i < overlap-overlap/4; ++i) {
    float shared = std::min(first[start+i].blank, next[i].blank);
    // A wide common pause tolerates more timing jitter than one high blank.
    for (int shift : {-1, 1}) {
      const size_t j = i+shift;
      if (j < overlap) shared += .5f*std::min(first[start+j].blank, next[j].blank);
    }
    const float score = shared - std::abs(float(i)-float(overlap/2))*.05f;
    if (score > best) { best = score; seam = i; }
  }
  first.resize(start+seam);
  first.insert(first.end(), next.begin()+seam, next.end());
}

struct ReviewBlock {
  uint32_t begin, count, offset_begin, offset_count;
};

// The second recording starts with 150 ms of silence, halfway between
// two 60 ms frames. Drop only a blank shared by both acoustic views.
inline std::vector<ReviewBlock> review_blocks(std::span<const Frame> first,
                                              std::span<const Frame> offset) {
  constexpr uint32_t minimum = 40;
  std::vector<ReviewBlock> blocks;
  uint32_t a = 0, b = 0;
  const auto n = uint32_t(first.size()), m = uint32_t(offset.size());
  while (n-a > 2*minimum) {
    uint32_t at = 0, other = 0;
    float best = 4.f;
    for (uint32_t i = a+minimum; i+minimum < n; ++i) {
      if (at && i > a+2*minimum) break;
      for (uint32_t j : {i+2, i+3}) {
        if (j <= b || j+minimum >= m) continue;
        float shared = std::min(first[i].blank, offset[j].blank);
        if (shared > best) { at = i; other = j; best = shared; }
      }
    }
    if (!at) break;
    blocks.push_back({a, at-a, b, other-b});
    a = at+1;
    b = other+1;
  }
  blocks.push_back({a, n-a, b, m-b});
  return blocks;
}

inline std::vector<std::vector<Path>> segments(std::span<const Frame> frames, uint32_t width,
                                               size_t minimum = 40) {
  std::vector<std::vector<Path>> blocks;
  while (frames.size() > 2*minimum) {
    // A blank has to beat the best symbol by four logits before it can separate two blocks.
    const size_t end = std::min(2*minimum, frames.size()-minimum-1);
    size_t cut = minimum;
    for (size_t i = minimum+1; i <= end; ++i)
      if (frames[i].blank > frames[cut].blank) cut = i;
    if (frames[cut].blank < 4.f) {
      cut = end+1;
      while (cut < frames.size()-minimum && frames[cut].blank < 4.f) ++cut;
      if (cut >= frames.size()-minimum) break;
    }
    blocks.push_back(search(frames.first(cut), width));
    frames = frames.subspan(cut+1);
  }
  blocks.push_back(search(frames, width));
  return blocks;
}

}  // namespace songyan::mobile::ctc
