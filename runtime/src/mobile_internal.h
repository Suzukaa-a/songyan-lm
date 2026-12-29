#pragma once

// Phrase correction and CTC spelling belong to the combined model and its tools.
#include "songyan_mobile.h"
#include "speech_internal.h"
#include "ctc_words.h"
#include "ctc_choices.h"

namespace songyan::mobile {
constexpr uint32_t V = 24576;
constexpr uint32_t E = 8;

using PhraseEvidence = std::function<bool(size_t, size_t, std::string_view)>;
int apply_terms(const sym_pronunciations* table, std::string& text,
                const sym_phrase* phrases, size_t count, double max_error,
                char* output, size_t capacity, const PhraseEvidence& check);

struct PronunciationCost {
  double proposed = 12.;
  double runner_up = 12.;
  bool present = false;
};
using PronunciationEvidence = std::function<PronunciationCost(size_t,uint16_t)>;

struct PhraseIndex {
  Mapped file;
  const double* rule = nullptr;
  const uint16_t* phones = nullptr;
  std::array<const uint16_t*, 9> table{};
  std::array<uint32_t, 9> sizes{};
  int open(const char* path);
  bool correct(std::string& text, uint32_t samples, const PronunciationEvidence& acoustic = {}) const;
};

struct EnglishDecision {
  bool decode = false;
  bool likely = false;
};

struct EnglishBranch {
  bool shared = false;
  bool bilingual = false;
  virtual ~EnglishBranch() = default;
  virtual EnglishDecision classify(const float* encoded, uint32_t n, bool brief) const = 0;
  virtual SpeechResult recognize(const float* pcm, uint32_t samples, const SpeechReader& read) const = 0;
};

int open_english(const Header& key, const char* path, std::unique_ptr<EnglishBranch>& out);

struct FrameDecoder {
  std::unique_ptr<EnglishBranch> english;
  const ctc::SpellingChoice* spelling_choice = nullptr;
  const ctc::SpellingChoice::Forest* spelling_trees = nullptr;
  std::array<float, 4> style{};
  virtual int load_style(const Header& key, const char* path) = 0;
  std::array<Floats, 3> intermediate;
  uint32_t min_english_words = 0;
  bool short_reply = false;
  bool written = false;
  ctc::WordTable spellings;
  // The keyboard owns the causal state. The audio layer supplies continuous inputs.
  using Step = const float* (*)(void*, const float*);
  virtual int lattice(std::vector<ctc::Frame>& frames) const = 0;
  virtual int review(const float* pcm, uint32_t samples, int view) = 0;
  virtual std::vector<std::vector<ctc::Path>> hypotheses(std::span<const ctc::Frame> first,
                                                          uint32_t width) const = 0;
  virtual int decode(const QMatrix& embed, void* context, Step step, uint32_t capacity,
                     uint32_t* ids, uint32_t limit, int* stop) = 0;
 protected:
  ~FrameDecoder() = default;
};

}  // namespace songyan::mobile
