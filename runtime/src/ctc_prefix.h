#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace songyan::mobile::ctc {

// Compute per-frame log normalizers and blank log-probabilities while counting
// collapsed non-blank greedy tokens in a single tiled projection pass.
template<class Interrupt, class Project>
bool prepare_if_needed(uint32_t frames, uint32_t tile_size, uint32_t vocab,
                       size_t words, Interrupt interrupt, Project project,
                       float* tile, float* normalizers, float* blank) {
  uint32_t last = 0;
  size_t count = 0;
  bool retry = false;
  for (uint32_t i = 0; i < frames; i += tile_size) {
    interrupt();
    const uint32_t width = std::min(frames - i, tile_size);
    project(i, tile, width);
    for (uint32_t j = 0; j < width; ++j) {
      const auto* row = tile + size_t(j) * vocab;
      const auto* best = std::max_element(row, row + vocab);
      const uint32_t word = uint32_t(best - row);
      const float peak = *best;
      float sum = 0;
      for (uint32_t z = 0; z < vocab; ++z) sum += std::exp(row[z] - peak);
      normalizers[i + j] = peak + std::log(sum);
      blank[i + j] = row[0] - normalizers[i + j];
      // Keep the previous label across tiles. A blank allows a repeat.
      if (!retry) {
        if (word && word != last && 5 * words < 4 * (++count)) retry = true;
        last = word;
      }
    }
  }
  return retry;
}

// Prefix probability counts all alignments starting with these tokens.
// Ending a sentence needs the smaller probability of exactly these tokens.
class Prefix {
  static constexpr float impossible = -std::numeric_limits<float>::infinity();
  std::vector<float> blank, word;
  float mass = 0.f;

  static float add(float a, float b) {
    if (a == impossible) return b;
    if (b == impossible) return a;
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a-b)));
  }

  float arrive(size_t frame, bool repeat, float token) const {
    // Adjacent identical labels need a blank between the two occurrences.
    return (repeat ? blank[frame] : add(blank[frame], word[frame])) + token;
  }

 public:
  Prefix() = default;
  explicit Prefix(std::span<const float> silence)
      : blank(silence.size()+1), word(blank.size(), impossible) {
    for (size_t t=0; t<silence.size(); ++t) blank[t+1] = blank[t] + silence[t];
  }

  float log_mass() const { return mass; }
  float end() const { return add(blank.back(), word.back()); }

  // Only surviving beams need a new alignment. Score the other candidates
  // without allocating frame buffers.
  float score(std::span<const float> token, bool repeat) const {
    float result = impossible;
    for (size_t t=0; t<token.size(); ++t)
      result = add(result, arrive(t, repeat, token[t]));
    return result;
  }

  Prefix extend(std::span<const float> token, std::span<const float> silence, bool repeat) const {
    Prefix next;
    next.blank.assign(blank.size(), impossible);
    next.word.assign(word.size(), impossible);
    next.mass = impossible;
    for (size_t t=0; t<token.size(); ++t) {
      const float entry = arrive(t, repeat, token[t]);
      next.word[t+1] = add(next.word[t] + token[t], entry);
      next.blank[t+1] = add(next.word[t], next.blank[t]) + silence[t];
      next.mass = add(next.mass, entry);
    }
    return next;
  }
};

}  // namespace songyan::mobile::ctc
