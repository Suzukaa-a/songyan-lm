// Run the mobile CTC search on training logits. Build with scripts/build_ctc_training_search.py.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "../runtime/src/ctc_search.h"

namespace py = pybind11;
namespace ctc = songyan::mobile::ctc;

using Choices = std::vector<std::vector<std::pair<ctc::Tokens, float>>>;

Choices segments(py::array_t<uint16_t> ids, py::array_t<float> logits, unsigned width, unsigned minimum) {
  const auto tokens = ids.unchecked<2>();
  const auto scores = logits.unchecked<2>();
  if (!width || !minimum || tokens.shape(0) != scores.shape(0) || tokens.shape(1) != 8 || scores.shape(1) != 9)
    throw py::value_error("Expected eight token IDs and nine CTC scores per frame");
  const py::gil_scoped_release release;
  std::vector<ctc::Frame> frames(tokens.shape(0));
  for (py::ssize_t t = 0; t < tokens.shape(0); ++t) {
    auto& frame = frames[t];
    frame.blank = scores(t, 0);
    for (size_t k = 0; k < frame.ids.size(); ++k) {
      frame.ids[k] = tokens(t, k);
      frame.weights[k] = scores(t, k+1);
    }
  }
  Choices output;
  for (auto& block : ctc::segments(frames, width, minimum)) {
    auto& paths = output.emplace_back();
    for (auto& path : block)
      paths.emplace_back(std::move(path.tokens), path.score);
  }
  return output;
}

#if defined(SONGYAN_SEARCH_AUDIO) || defined(SONGYAN_SEARCH_KEYBOARD)
#include "../runtime/src/key_alignment.h"
#include <fstream>
#include <mutex>

// Keep the IME dictionary and edit penalties fixed. Teacher-forced paths
// use the same word arcs and edit budget as the on-device prefix search.
class KeyChoices {
  std::unique_ptr<sym_spelling, decltype(&sym_spelling_close)> index{nullptr, sym_spelling_close};
  std::unique_ptr<sym_model, decltype(&sym_close)> model{nullptr, sym_close};
  std::string syllables;
  using Graph = songyan::mobile::SpellingGraph;
  using Option = std::tuple<std::string, float, unsigned>;

  static std::pair<float, unsigned> prior(const Graph& graph, std::string_view text) {
    // Many segmentations share a string. Keep the strongest reachable one
    // for each (key position, text prefix, remaining edit budget).
    using State = std::pair<size_t, unsigned>;
    std::vector<std::map<State, float>> best(graph.next.size());
    best[0][{0, 0}] = 0.f;
    for (size_t i = 0; i+1 < graph.next.size(); ++i) {
      for (auto [state, score] : best[i]) {
        auto [offset, used] = state;
        const auto tail = text.substr(offset);
        for (const auto& word : graph.next[i]) {
          unsigned cost = used + word.cost;
          if (cost > 40 || !tail.starts_with(word.remaining)) continue;
          if (word.score + graph.bound(word.pos, cost) < graph.bound(i, used)-13.f) continue;
          const State next{offset+word.remaining.size(), cost};
          auto [found, inserted] = best[word.pos].try_emplace(next, score+word.score);
          if (!inserted) found->second = std::max(found->second, score+word.score);
        }
      }
    }
    std::pair<float, unsigned> winner{-INFINITY, 0};
    for (const auto& [state, score] : best.back())
      if (state.first == text.size() && score > winner.first) winner = {score, state.second};
    return winner;
  }

 public:
  KeyChoices(const std::string& path, const std::string& keyboard, const std::string& hint)
      : syllables(hint) {
    if (keyboard.empty() && !hint.empty())
      throw std::invalid_argument("A syllable prior needs the mobile keyboard");
    sym_spelling* file = nullptr;
    if (sym_spelling_open(path.c_str(), &file) != SYM_OK)
      throw std::runtime_error("Cannot open keyboard spelling index");
    index.reset(file);
    if (!keyboard.empty()) {
      sym_model* m = nullptr;
      if (sym_open(keyboard.c_str(), &m)) throw std::runtime_error("Cannot open keyboard model");
      model.reset(m);
    }
  }

  std::vector<Option> choose(int layout, const std::string& keys, const std::string& text, unsigned width) const {
    if (width < 2 || width > 32) throw std::invalid_argument("Choose 2 to 32 text candidates");
    py::gil_scoped_release release;
    sym_spelling_candidate pool[32];
    int n;
    if (model) {
      // Each worker starts at BOS. Neither the query nor its label is a prompt.
      sym_context* raw = nullptr;
      if (sym_create(model.get(), songyan::mobile::max_keys+3, &raw))
        throw std::runtime_error("Cannot create keyboard training session");
      std::unique_ptr<sym_context, decltype(&sym_free)> ctx(raw, sym_free);
      if (!syllables.empty() && sym_attach_syllable_prior(ctx.get(), syllables.c_str()))
        throw std::runtime_error("Cannot load the syllable prior for this keyboard");
      constexpr uint32_t bos = 1;
      if (sym_forward(ctx.get(), 0, &bos, 1)) throw std::runtime_error("Cannot prime keyboard");
      n = sym_compose(ctx.get(), index.get(), layout, keys.data(), keys.size(), pool, std::min(width, 4u));
    } else {
      n = sym_spelling_search(index.get(), layout, keys.data(), keys.size(), pool, width);
    }
    if (n < 0) throw std::runtime_error("Spelling lookup failed");
    if (!n) return {};
    Graph graph;
    if (graph.build(index.get(), layout, keys) != SYM_OK) throw std::runtime_error("Invalid spelling graph");
    const auto [score, cost] = prior(graph, text);
    if (!std::isfinite(score)) return {};
    std::vector<Option> result{{text, score, cost}};
    for (int i = 0; i < n; ++i) {
      if (text == pool[i].text) continue;
      const auto [s, d] = prior(graph, pool[i].text);
      if (std::isfinite(s)) result.emplace_back(pool[i].text, s, d);
    }
    return result;
  }
};

#endif

#ifdef SONGYAN_SEARCH_AUDIO
// Use the same time-offset review and token boundaries as the device. Keep
// transcripts and reference costs entirely outside the acoustic decoder.
class SpeechChoices {
  std::unique_ptr<songyan::mobile::Acoustic> audio;
  std::mutex mutex;

 public:
  SpeechChoices(const std::string& keyboard, const std::string& speech) {
    songyan::mobile::Header h;
    std::ifstream key(keyboard, std::ios::binary);
    if (!key.read(reinterpret_cast<char*>(&h), sizeof(h)) || std::memcmp(h.magic, "SYNM", 4) ||
        songyan::mobile::open_ctc(h, speech.c_str(), audio))
      throw py::value_error("Use a paired keyboard and CTC speech model");
  }

  std::vector<size_t> choose(const std::vector<std::vector<std::pair<std::string, float>>>& paths) {
    // The English word can begin in one acoustic block and end in the next.
    // Keep the production spelling search when comparing two keyboard models.
    std::vector<std::vector<ctc::Choice>> chunks;
    for (const auto& paths_at_time : paths) {
      if (paths_at_time.empty()) throw py::value_error("An acoustic block needs a candidate");
      auto& row = chunks.emplace_back();
      for (const auto& [text, score] : paths_at_time) row.push_back({text, score, nullptr});
    }
    auto& table = audio->frame_decoder()->spellings;
    if (!table.offsets.empty() && !chunks.empty()) return table.choose(chunks);
    std::vector<size_t> selected;
    for (const auto& row : chunks) {
      auto best = std::max_element(row.begin(), row.end(), [](const auto& a, const auto& b) {
        return a.score < b.score;
      });
      selected.push_back(size_t(best-row.begin()));
    }
    return selected;
  }

  Choices decode(py::array_t<float, py::array::c_style | py::array::forcecast> pcm,
                 uint32_t width, bool review) {
    if (pcm.ndim() != 1 || pcm.size() < 400 || pcm.size() > 35*16000 || !width || width > 32)
      throw py::value_error("Expected 16 kHz mono audio up to 35 seconds and a width from 1 to 32");
    const float* x = pcm.data();
    auto n = uint32_t(pcm.size());
    py::gil_scoped_release release;
    std::scoped_lock guard(mutex);
    if (!std::all_of(x, x+n, [](float v) { return std::isfinite(v); }))
      throw std::invalid_argument("Expected finite audio samples");
    audio->clear();
    auto* decoder = audio->frame_decoder();
    std::vector<ctc::Frame> frames;
    if (audio->prepare(x, n) || (review && decoder->review(x, n, SYM_REVIEW_EXTENDED)) ||
        decoder->lattice(frames))
      throw std::runtime_error("Could not run the mobile acoustic model");
    Choices result;
    if (!frames.empty()) {
      for (auto& part : decoder->hypotheses(frames, width)) {
        auto& block = result.emplace_back();
        for (auto& path : part) block.emplace_back(std::move(path.tokens), path.score);
      }
    }
    return result;
  }
};
#endif

PYBIND11_MODULE(ctc_training_search, module) {
#if defined(SONGYAN_SEARCH_AUDIO) || defined(SONGYAN_SEARCH_KEYBOARD)
  py::class_<KeyChoices>(module, "KeyChoices")
      .def(py::init<const std::string&, const std::string&, const std::string&>(),
           py::arg("spelling"), py::arg("keyboard")="", py::arg("syllables")="")
      .def("choose", &KeyChoices::choose, py::arg("layout"), py::arg("keys"),
           py::arg("text"), py::arg("width")=8);
#endif
#ifdef SONGYAN_SEARCH_AUDIO
  py::class_<SpeechChoices>(module, "SpeechChoices")
      .def(py::init<const std::string&, const std::string&>())
      .def("choose", &SpeechChoices::choose)
      .def("decode", &SpeechChoices::decode, py::arg("pcm"), py::arg("width")=12, py::arg("review")=true);
#endif
  module.def("segments", &segments);
}
