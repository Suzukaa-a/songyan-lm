// Standalone demo of the mobile C API. Run songyan without arguments for usage.
#include "songyan_mobile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;

int check(int n, const char* action) {
  if (n < 0) throw std::runtime_error(std::string(action) + " (" + std::to_string(n) + ")");
  return n;
}

uint32_t u16(const unsigned char* p) { return p[0] | (uint32_t(p[1]) << 8); }
uint32_t u32(const unsigned char* p) { return u16(p) | (u16(p+2) << 16); }

std::vector<float> read_wave(const char* path) {
  constexpr char format[] = "Use a mono, 16 kHz, 16-bit PCM WAV file.";
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open the recording. Check the WAV file path.");
  unsigned char header[16];
  auto read = [&](std::streamsize n) {
    return bool(file.read(reinterpret_cast<char*>(header), n));
  };
  if (!read(12) || std::memcmp(header, "RIFF", 4) || std::memcmp(header+8, "WAVE", 4))
    throw std::runtime_error(format);
  bool pcm = false;
  while (read(8)) {
    const uint32_t bytes = u32(header+4);
    const auto next = file.tellg() + (std::streamoff(bytes) + (bytes & 1u));
    if (!std::memcmp(header, "fmt ", 4)) {
      if (bytes < 16 || !read(16) || u16(header) != 1 || u16(header+2) != 1 ||
          u32(header+4) != 16000 || u16(header+14) != 16) throw std::runtime_error(format);
      pcm = true;
    } else if (!std::memcmp(header, "data", 4) && pcm) {
      if (bytes < 800 || bytes % 2) throw std::runtime_error(format);
      // Check the WAV payload before allocating from its untrusted length.
      auto start = file.tellg();
      file.seekg(0, std::ios::end);
      if (file.tellg()-start < std::streamoff(bytes)) throw std::runtime_error(format);
      file.seekg(start);
      std::array<unsigned char, 16384> data;
      std::vector<float> samples(bytes/2);
      for (size_t i = 0; i < samples.size();) {
        const size_t count = std::min(samples.size()-i, data.size()/2);
        if (!file.read(reinterpret_cast<char*>(data.data()), 2*count)) throw std::runtime_error(format);
        for (size_t j = 0; j < count; ++j)
          samples[i++] = int16_t(u16(data.data()+2*j)) / 32768.f;
      }
      return samples;
    }
    file.seekg(next);
  }
  throw std::runtime_error(format);
}

void compose(sym_model* model, sym_context* ctx, const fs::path& root, int layout,
             std::string_view keys, std::string_view history) {
  sym_spelling* raw = nullptr;
  check(sym_spelling_open((root/"spelling.sykl").string().c_str(), &raw), "Check spelling.sykl");
  std::unique_ptr<sym_spelling, decltype(&sym_spelling_close)> index(raw, &sym_spelling_close);
  std::array<uint32_t, 512> prefix{1};
  int n = check(sym_encode(model, history.data(), history.size(), prefix.data()+1, prefix.size()-1),
                "Shorten the preceding text");
  check(sym_forward(ctx, 0, prefix.data(), 1+n), "Cannot read the preceding text");
  sym_spelling_candidate candidates[4];
  int rows = check(sym_compose(ctx, index.get(), layout, keys.data(), keys.size(), candidates, 4),
                   "Check the spelling and use lower-case keys");
  if (!rows) throw std::runtime_error("No complete candidate. Try another spelling.");
  for (int i = 0; i < rows; ++i) std::cout << candidates[i].text << '\n';
}

void transcribe(sym_model* model, sym_context* ctx, const fs::path& root, const std::string& tier,
                const char* file, const std::vector<sym_phrase>& phrases, bool review) {
  auto audio = read_wave(file);
  check(sym_attach_audio(ctx, (root/tier/"audio.syma").string().c_str()), "Check the matching audio.syma");
  const auto folder = root/tier;
  // Per-call terms require the live CTC alignment before the audio is cleared.
  const bool routed = review && phrases.empty();
  if (routed) {
    if (fs::exists(folder/"english.syen"))
      check(sym_attach_english(ctx, (folder/"english.syen").string().c_str()), "Check english.syen");
    if (fs::exists(folder/"mandarin.symr") || fs::exists(folder/"mandarin.syma") ||
        fs::exists(folder/"mandarin.syrg")) {
      check(sym_attach_mandarin(ctx, (folder/"mandarin.symr").string().c_str(),
                                (folder/"mandarin.syma").string().c_str()), "Check the paired Mandarin weights");
      if (fs::exists(folder/"mandarin.syrg"))
        check(sym_attach_mandarin_gate(ctx, (folder/"mandarin.syrg").string().c_str()), "Check mandarin.syrg");
    }
    if (fs::exists(root/"phrases.sypi"))
      check(sym_attach_phrase_index(ctx, (root/"phrases.sypi").string().c_str()), "Check phrases.sypi");
  }
  auto start = std::chrono::steady_clock::now();
  const uint32_t samples = uint32_t(audio.size());
  std::array<uint32_t, 4096> ids{};
  int stop, n;
  if (routed) {
    int english;
    n = check(sym_transcribe_routed(ctx, audio.data(), samples, 12, .1f, 8.f, 2.f,
                                    ids.data(), ids.size(), &stop, &english), "Transcription failed");
  } else {
    const float weight = tier == "S" ? .05f : .1f, bonus = tier == "S" ? 6.f : 8.f;
    if (samples > 35u*16000) {
      if (!phrases.empty()) throw std::runtime_error("Use a recording of up to 35 seconds with custom terms.");
      n = check(sym_transcribe_recording(ctx, audio.data(), samples, 12, weight, bonus, 0, 2.f,
                                         ids.data(), ids.size(), &stop), "Transcription failed");
    } else {
      int status = review ? sym_prepare_audio_reviewed(ctx, audio.data(), samples, SYM_REVIEW_OFFSET)
                          : sym_prepare_audio(ctx, audio.data(), samples);
      check(status, "Cannot encode the recording");
      n = check(sym_transcribe_pruned(ctx, 12, weight, bonus, 0, 2.f,
                                     ids.data(), ids.size(), &stop), "Transcription failed");
    }
  }
  if (stop) throw std::runtime_error("Transcript truncated. Use a shorter recording.");
  std::vector<char> bytes(16384);
  if (phrases.empty()) {
    bytes.resize(check(sym_decode(model, ids.data(), n, nullptr, 0), "Cannot size transcript"));
    n = check(sym_decode(model, ids.data(), n, bytes.data(), bytes.size()), "Cannot decode transcript");
  } else {
    sym_pronunciations* raw = nullptr;
    check(sym_pronunciations_open((root/"pronunciations.syph").string().c_str(), &raw), "Check pronunciations.syph");
    std::unique_ptr<sym_pronunciations, decltype(&sym_pronunciations_close)> table(raw, &sym_pronunciations_close);
    n = check(sym_apply_spoken_phrases(ctx, table.get(), phrases.data(), phrases.size(), .24, 3.f,
                                       bytes.data(), bytes.size()), "Check the supplied phrases");
  }
  std::cout.write(bytes.data(), n) << '\n';
  std::chrono::duration<double> wall = std::chrono::steady_clock::now()-start;
  std::cerr << audio.size()/16000. << " s of audio, " << wall.count() << " s inference\n";
}
}  // namespace

int main(int argc, char** argv) try {
  std::string_view action = argc > 2 ? argv[2] : "";
  if (argc < 4 || (std::string_view(argv[1]) != "S" && std::string_view(argv[1]) != "M") ||
      (action != "asr" && action != "asr-fast" && ((action != "pinyin" && action != "flypy") || argc > 5))) {
    std::cerr << "Run from a Songyan model directory.\n"
                 "  songyan S|M pinyin|flypy KEYS [PRECEDING_TEXT]\n"
                 "  songyan S|M asr|asr-fast INPUT.wav [TERM ...]\n"
                 "Use asr for automatic language selection. asr-fast and custom terms use the shared encoder.\n"
                 "Audio must be 16 kHz, mono, PCM16. Custom terms support up to 35 s.\n";
    return 2;
  }
  const std::string tier = argv[1];
  const auto package = fs::absolute(argv[0]).parent_path();
  const auto root = fs::exists(package/tier/"keyboard.sym") ? package : fs::current_path();
  sym_model* m = nullptr;
  check(sym_open((root/tier/"keyboard.sym").string().c_str(), &m), "Open the model directory containing S and M");
  std::unique_ptr<sym_model, decltype(&sym_close)> model(m, &sym_close);
  sym_context* c = nullptr;
  check(sym_create(m, 1024, &c), "Cannot allocate the session");
  std::unique_ptr<sym_context, decltype(&sym_free)> ctx(c, &sym_free);
  if (action == "asr" || action == "asr-fast") {
    std::vector<sym_phrase> phrases;
    for (int i = 4; i < argc; ++i) phrases.push_back({argv[i], std::strlen(argv[i])});
    transcribe(m, c, root, tier, argv[3], phrases, action == "asr");
  } else {
    const auto prior = root/tier/"keyboard.syla";
    if (fs::exists(prior))
      check(sym_attach_syllable_prior(c, prior.string().c_str()), "Check the matching keyboard.syla");
    compose(m, c, root, action == "flypy" ? SYM_FLYPY : SYM_PINYIN, argv[3], argc > 4 ? argv[4] : "");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
