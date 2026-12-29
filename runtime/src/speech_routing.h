#pragma once

#include "songyan_dictation.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace songyan::mobile {
struct SpeechReview;
// Unwind the same workspace owners as a failed decode. Never flush a partial
// prefix to the caller or try a different recognizer after cancellation.
struct SpeechInterrupt {
  sym_aed_cancelled check = nullptr;
  void* context = nullptr;
  struct Cancelled {};
  void operator()() const {
    if (check && check(context)) throw Cancelled{};
  }
};
}

namespace songyan::mobile::dictation {
struct Decode;
enum class Mode { reject, base, mandarin };
using Check = std::function<Mode(const float*, uint32_t)>;
using CheckText = std::function<bool(int, std::string_view)>;

// One recording owns the prefix. Its PCM callback and cancellation check
// are valid only on the calling thread and only until advance returns.
struct Prefix {
  using Copy = std::function<void(uint32_t, float*, uint32_t)>;
  Prefix();
  virtual ~Prefix();
  virtual bool advance(uint32_t samples, const Copy& copy) = 0;
  virtual std::span<const float> completed() const = 0;
  void prefill(sym_dictation* model, const Check& check);
  void invalidate();
  std::unique_ptr<Decode> decoder;
  uint32_t screened = 0, retained = 0;
  Mode mode = Mode::reject;
  virtual int finish(const float* pcm, uint32_t samples, SpeechInterrupt interrupt) = 0;
};
std::unique_ptr<Prefix> create_prefix(sym_dictation* model);
inline Mode mode_for_language(int language) {
  // The long-form attention update was fitted to Mandarin recordings.
  if (language == SYM_DICTATION_MANDARIN) return Mode::mandarin;
  return language == SYM_DICTATION_ENGLISH ? Mode::base : Mode::reject;
}
int read_screened(sym_dictation* model, const float* pcm, uint32_t samples,
                  std::string& text, int& stop, int& language, const Check& check,
                  SpeechInterrupt interrupt = {}, SpeechReview* review = nullptr,
                  std::unique_ptr<Prefix> prefix = {}, const CheckText& check_text = {});
}

namespace songyan::mobile::aed {

// Repeating a syllable can be deliberate. Request a fresh acoustic cut only
// for a sustained loop, leaving the decision about the words to the decoder.
inline bool stalled_tail(std::span<const uint32_t> tokens) {
  for (size_t period = 1; period <= 8; ++period) {
    const size_t run = period == 1 ? 16 : std::max<size_t>(32, 7 * period);
    if (tokens.size() < run) break;
    if (std::equal(tokens.end() - run, tokens.end() - period, tokens.end() - run + period))
      return true;
  }
  return false;
}

// A steady or sweeping tone obeys x[t-d]+x[t+d] = 2*cos(w*d)*x[t].
// Speech can match briefly. Only skip a window made entirely of high tones.
inline bool tone_only(std::span<const float> pcm) {
  constexpr size_t frame = 160, lag = 4;
  constexpr unsigned min_frames = 40;
  if (pcm.size() < frame * min_frames) return false;
  unsigned tones = 0;
  while (pcm.size() >= frame) {
    float energy = 0, curvature = 0, cross = 0;
    for (size_t i = lag; i < frame - lag; ++i) {
      const float x = pcm[i], y = 2*x - pcm[i-lag] - pcm[i+lag];
      energy += x*x;
      curvature += y*y;
      cross += x*y;
    }
    if (energy > 0) {
      if (cross <= .65f*energy || cross*cross <= .90f*energy*curvature) return false;
      ++tones;
    }
    pcm = pcm.subspan(frame);
  }
  return tones >= min_frames;
}

enum class SpeechWindow { Full, Split, Preview, ShortRecording };

enum class EnglishWindow { Off, Reply, Standard };

inline EnglishWindow english_window(uint32_t samples, SpeechWindow window, bool compact) {
  if (!compact || window == SpeechWindow::Preview || samples > 35*16000)
    return EnglishWindow::Off;
  if (samples >= 2*16000) return EnglishWindow::Standard;
  // A final fragment after an acoustic cut has no independent language context.
  return window == SpeechWindow::ShortRecording ? EnglishWindow::Reply : EnglishWindow::Off;
}

inline bool inspect_activity(uint32_t samples, SpeechWindow window) {
  // A short reply gets a second check from the beam. Never judge a short
  // tail that follows a pause as an independent reply. The activity model
  // was trained on windows of at most ten seconds.
  if (window == SpeechWindow::ShortRecording) return samples >= 12800 && samples < 2*16000;
  return (window == SpeechWindow::Preview || samples >= 2*16000) && samples <= 10*16000;
}

struct ForeignSpeech {
  float peaks[4]{};

  // A word can be spread over several frames. Pool its strongest detections
  // without diluting the result in a long stretch of monolingual speech.
  float observe(const float logits[3], int language) {
    float peak = std::max({logits[0],logits[1],logits[2]});
    float blank = std::exp(logits[0]-peak), han = std::exp(logits[1]-peak),
          latin = std::exp(logits[2]-peak);
    float p = (language==SYM_DICTATION_MANDARIN ? latin : han)/(blank+han+latin);
    for (auto& prior : peaks) if (p>prior) std::swap(p,prior);
    return peaks[0]+peaks[1]+peaks[2]+peaks[3];
  }
};

struct ScriptEvidence {
  uint32_t han = 0, latin = 0, words = 0;
  bool in_word = false;

  void observe(std::string_view piece) {
    if (piece.empty() || piece.front()=='<') return;
    for (size_t i=0; i<piece.size(); ++i) {
      const auto c = uint8_t(piece[i]);
      if ((c == 0xe3 && i+1 < piece.size() && uint8_t(piece[i+1]) >= 0x90) ||
          (c >= 0xe4 && c <= 0xe9)) ++han;
      const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
      if (letter) {
        ++latin;
        if (!in_word) ++words;
      }
      in_word = letter;
    }
  }

  int language() const {
    // A single name can span several CTC pieces in a Mandarin passage.
    if (han >= 32 && words <= 1) return SYM_DICTATION_MANDARIN;
    if (latin >= 32 && !han) return SYM_DICTATION_ENGLISH;
    return SYM_DICTATION_OTHER;
  }
};

// Once a window is ambiguous, don't mix independently decoded text with a
// different recognizer's output. Replay only when earlier pieces need undoing.
struct RecordingChoice {
  int language = SYM_DICTATION_OTHER;
  bool primary = false;
  uint32_t spans = 0;
  bool latin = false;

  // A hesitation rules out long-form Mandarin immediately. Numbers and
  // punctuation can precede the first letter, so require it only at EOS.
  bool allows_text(int decoder, std::string_view text, bool inspect_text, bool complete) {
    if (decoder == SYM_DICTATION_MANDARIN &&
        (text.find("呃") != text.npos || text.find("嗯") != text.npos)) return false;
    if (!inspect_text) return true;
    // Spaces, hyphens and punctuation inside a name are not language changes.
    // Preserve the previous script across quiet cuts in the same recording.
    bool han = false, english = false;
    for (size_t i=0; i<text.size(); ++i) {
      const auto c = uint8_t(text[i]);
      if ((c == 0xe3 && i+1 < text.size() && uint8_t(text[i+1]) >= 0x90) ||
          (c >= 0xe4 && c <= 0xe9)) {
        han = true;
        latin = false;
      } else if ((c>='a' && c<='z') || (c>='A' && c<='Z')) {
        if (!latin) ++spans;
        latin = english = true;
      }
    }
    return decoder == SYM_DICTATION_MANDARIN ? (!complete || han) && spans <= 1
                                              : (!complete || english) && !han;
  }

  bool accept(int acoustic, int decoder, int stop, std::string_view text, bool inspect_text=false) {
    if (!acoustic || acoustic != decoder || (language && language != decoder) ||
        stop != SYM_EOS || text.empty() ||
        !allows_text(decoder,text,inspect_text,true)) primary = true;
    if (primary) return false;
    language = decoder;
    return true;
  }
  bool restart() const { return primary && language != SYM_DICTATION_OTHER; }
};

}  // namespace songyan::mobile::aed
