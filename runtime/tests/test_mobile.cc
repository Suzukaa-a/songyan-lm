#include "songyan_mobile.h"
#include "songyan_dictation.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>
#include <string>
#include <string_view>
#include <thread>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__ANDROID__)
#include <cinttypes>
#endif

#define REQUIRE(expr) do { if (!(expr)) { std::fprintf(stderr, "Failed at %d: %s\n", \
  __LINE__, #expr); return 1; } } while (0)

static uint64_t footprint(bool peak = false) {
#if defined(__APPLE__)
  task_vm_info_data_t info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count)
      == KERN_SUCCESS) return peak ? info.ledger_phys_footprint_peak : info.phys_footprint;
#elif defined(__ANDROID__)
  // Android lacks the Apple footprint ledger. Report private dirty pages at the sampled points.
  static uint64_t high = 0;
  if (FILE* f = std::fopen("/proc/self/smaps_rollup", "r")) {
    char line[192];
    uint64_t kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
      if (std::sscanf(line, "Private_Dirty: %" SCNu64 " kB", &kb) == 1) break;
    }
    std::fclose(f);
    high = std::max(high, kb * 1024);
    return peak ? high : kb * 1024;
  }
#endif
  return 0;
}

static int check_phrases(const char* path) {
  using namespace std::string_view_literals;
  sym_pronunciations* table = nullptr;
  REQUIRE(sym_pronunciations_open(path, &table) == SYM_OK);
  const sym_phrase terms[] = {{"松烟公园", 12}, {"John Roberts", 12}, {"Abbott", 6}};
  const auto raw = "明天去松燕公园，找 Jon Roberts。"sv;
  const auto expected = "明天去松烟公园，找 John Roberts。"sv;
  char out[160];
  int size = sym_apply_phrases(table, raw.data(), raw.size(), terms, 3, .24, out, sizeof(out));
  REQUIRE(size == int(expected.size()) && std::string_view(out, size) == expected);
  REQUIRE(sym_apply_phrases(table, raw.data(), raw.size(), terms, 3, .24, nullptr, 0) == size);
  REQUIRE(sym_apply_phrases(table, raw.data(), raw.size(), terms, 3, .24, out, 4) == SYM_LIMIT);
  const auto long_name = "abcdefghijklmnopqrstuvwxy"sv;
  const auto misspelled = "abcdefghi000000pqrstuvwxy"sv;
  const sym_phrase name{long_name.data(), long_name.size()};
  const auto typo = "abcdefghiXXXXXXpqrstuvwxy"sv;
  size = sym_apply_phrases(table, typo.data(), typo.size(), &name, 1, .24, out, sizeof(out));
  REQUIRE(size == int(long_name.size()) && std::string_view(out, size) == long_name);
  size = sym_apply_phrases(table, misspelled.data(), misspelled.size(), terms, 3, .24, out, sizeof(out));
  REQUIRE(size == int(misspelled.size()) && std::string_view(out, size) == misspelled);
  sym_pronunciations_close(table);
  return 0;
}

static int check_readings(sym_spelling* index) {
  struct Case { int layout; const char* keys; float cost; };
  for (const auto& test : {Case{SYM_PINYIN, "zheshiyigeceshi", 0.f},
                           Case{SYM_PINYIN, "zheshiyigecsehi", 1.f},
                           Case{SYM_PINYIN, "zheshiyigeceshiu", 1.f},
                           Case{SYM_FLYPY, "veuiyigeecui", 1.f},
                           Case{SYM_FLYPY, "veuiyigeceu", 1.f}}) {
    sym_spelling_candidate choices[4];
    int n = sym_spelling_search(index, test.layout, test.keys, std::strlen(test.keys), choices, 4);
    REQUIRE(n > 0 && n <= 4);
    REQUIRE(std::any_of(choices, choices+n, [&](auto& r) {
      return r.distance == test.cost && !std::strcmp(r.text, "这是一个测试");
    }));
  }
  return 0;
}

static int check_suggestions(sym_context* c, sym_spelling* index) {
  const char* keys = "zheshiyigecsehi";
  const uint32_t bos = 1;
  REQUIRE(sym_forward(c, 0, &bos, 1) == SYM_OK);
  std::vector<float> before(24576), after(24576);
  REQUIRE(sym_logits(c, before.data(), before.size()) == SYM_OK);
  sym_spelling_candidate out[8];
  const sym_spelling_ranker ranker{.2f, .1f, -3.f, -.5f, 1.f, -.05f, .1f, .3f};
  int n = sym_suggest(c, 1, index, SYM_PINYIN, keys, std::strlen(keys), &ranker, 1, out, 8);
  REQUIRE(n >= 2 && n <= 8);
  REQUIRE(std::any_of(out, out+n, [](auto& r) { return !std::strcmp(r.text, "这是一个测试"); }));
  for (const auto& test : {std::pair{SYM_PINYIN, keys}, std::pair{SYM_FLYPY, "veuiyigeecui"}}) {
    const auto [layout, raw] = test;
    int k = sym_compose(c, index, layout, raw, std::strlen(raw), out, 4);
    REQUIRE(k > 0 && k <= 4);
    REQUIRE(std::any_of(out, out+k, [](auto& r) { return !std::strcmp(r.text, "这是一个测试"); }));
    const auto first = out[0];
    REQUIRE(sym_compose(c, index, layout, raw, std::strlen(raw), out, 1) == 1);
    REQUIRE(!std::strcmp(out[0].text, first.text));
  }
  // Cross several word boundaries, erase a syllable, and restore it.
  const char* sentence = "jintiantianqihenhaowomenyiqiqugongyuanwan";
  const auto size = std::strlen(sentence);
  for (size_t end = 1; end <= size; ++end)
    REQUIRE(sym_compose(c, index, SYM_PINYIN, sentence, end, out, 4) >= 0);
  sym_spelling_candidate restored[4];
  const int count = sym_compose(c, index, SYM_PINYIN, sentence, size-3, restored, 4);
  REQUIRE(count > 0);
  const int repeated = sym_compose(c, index, SYM_PINYIN, sentence, size, restored, 4);
  REQUIRE(repeated > 0);
  REQUIRE(sym_forward(c, 0, &bos, 1) == SYM_OK);
  int fresh = sym_compose(c, index, SYM_PINYIN, sentence, size, out, 4);
  REQUIRE(fresh > 0);
  REQUIRE(repeated == fresh);
  for (int i = 0; i < fresh; ++i) {
    REQUIRE(!std::strcmp(restored[i].text, out[i].text));
    REQUIRE(restored[i].distance == out[i].distance);
  }
  REQUIRE(sym_logits(c, after.data(), after.size()) == SYM_OK);
  REQUIRE(before == after);
  return 0;
}

// test_mobile [--prior keyboard.syla] keyboard.sym audio.syma recording.f32 [ranked|pruned|offset|mandarin|adaptive|extended|recording|routed] [spelling.sykl] [pronunciations.syph] [english.syen] [phrases.sypi] [mandarin.symr mandarin.syma [mandarin.syrg]] (mono, 16 kHz).
static int spoken_roundtrip(sym_model* model, const char* audio, const char* recording, const char* method,
                            const char* spelling, const char* pronunciations, const char* english,
                            const char* phrases, const char* reader, const char* encoder, const char* gate,
                            const char* prior) {
  using clock = std::chrono::steady_clock;
  const auto before = footprint();
  sym_context* c = nullptr;
  REQUIRE(sym_create(model, 1024, &c) == SYM_OK);
  if (prior) REQUIRE(sym_attach_syllable_prior(c, prior) == SYM_OK);
  const char* text = "会议用 Zoom，幫我試下 🎙️";
  uint32_t ids[512];
  int n = sym_encode(model, text, std::strlen(text), ids, 512);
  REQUIRE(n > 0);
  char decoded[4096] = {};
  REQUIRE(sym_decode(model, ids, n, decoded, sizeof(decoded)) == int(std::strlen(text)));
  REQUIRE(std::strcmp(text, decoded) == 0);
  const char* keys = "jintianzoom";
  const int prefix = sym_begin_keys(c, SYM_PINYIN, keys, std::strlen(keys));
  // Wordpiece models encode one key per byte, while mobile models can merge adjacent keys.
  REQUIRE(prefix > 5 && prefix <= int(std::strlen(keys))+5);
  std::vector<float> first(24576), after(24576);
  REQUIRE(sym_logits(c, first.data(), first.size()) == SYM_OK);
  const int shorter = sym_begin_keys(c, SYM_PINYIN, "jintian", 7);
  REQUIRE(shorter > 5 && shorter <= 12);
  REQUIRE(sym_begin_keys(c, SYM_PINYIN, keys, std::strlen(keys)) == prefix);
  REQUIRE(sym_logits(c, after.data(), after.size()) == SYM_OK);
  REQUIRE(first == after);
  const auto keyboard = footprint();
  sym_spelling* index = nullptr;
  if (spelling) {
    REQUIRE(sym_spelling_open(spelling, &index) == SYM_OK);
    REQUIRE(check_readings(index) == 0);
    REQUIRE(check_suggestions(c, index) == 0);
  }
  sym_pronunciations* table = nullptr;
  if (pronunciations) REQUIRE(sym_pronunciations_open(pronunciations, &table) == SYM_OK);
  const auto dictionary = footprint();
  FILE* f = std::fopen(recording, "rb");
  REQUIRE(f);
  const bool routed = !std::strcmp(method, "routed");
  const bool whole = routed || !std::strcmp(method, "recording");
  std::vector<float> pcm;
  float block[16384];
  while (size_t read = std::fread(block, sizeof(float), 16384, f))
    pcm.insert(pcm.end(), block, block+read);
  REQUIRE(std::feof(f));
  std::fclose(f);
  const auto samples = pcm.size();
  REQUIRE(samples >= 400 && samples <= UINT32_MAX);
  REQUIRE(sym_attach_audio(c, audio) == SYM_OK);
  if (routed) {
    if (english) {
      REQUIRE(sym_attach_english(c, audio) == SYM_FORMAT);
      REQUIRE(sym_attach_english(c, english) == SYM_OK);
    }
    if (reader) {
      REQUIRE(sym_attach_mandarin_gate(c, gate) == SYM_NO_AUDIO);
      REQUIRE(sym_attach_mandarin(c, reader, encoder) == SYM_OK);
      REQUIRE(sym_attach_mandarin(c, reader, audio) == SYM_FORMAT);
      if (gate) {
        REQUIRE(sym_attach_mandarin_gate(c, gate) == SYM_OK);
        REQUIRE(sym_attach_mandarin_gate(c, english) == SYM_FORMAT);
      }
    }
    if (phrases) {
      REQUIRE(sym_attach_phrase_index(c, phrases) == SYM_OK);
      REQUIRE(sym_attach_phrase_index(c, audio) == SYM_FORMAT);
      std::string result(std::strlen(text), '\0');
      REQUIRE(sym_review_transcript(c,text,result.size(),16000*35,result.data(),result.size()) == int(result.size()));
      REQUIRE(result == text);
    }
  }
  const auto start = clock::now();
  int view = !std::strcmp(method, "extended") ? SYM_REVIEW_EXTENDED :
             !std::strcmp(method, "adaptive") ? SYM_REVIEW_ADAPTIVE :
             !std::strcmp(method, "mandarin") ? SYM_REVIEW_MANDARIN :
             !std::strcmp(method, "offset") ? SYM_REVIEW_OFFSET : 0;
  if (view) REQUIRE(sym_prepare_audio_reviewed(c, pcm.data(), uint32_t(samples), view) == SYM_OK);
  else if (!whole) REQUIRE(sym_prepare_audio(c, pcm.data(), uint32_t(samples)) == SYM_OK);
  const auto ready = clock::now();
  const auto prepared = footprint();
  int stop;
  int generated, used = 0;
  if (routed)
    generated = sym_transcribe_routed(c, pcm.data(), uint32_t(samples), 12, .1f, 8.f, 2.f, ids, 512, &stop, &used);
  else if (whole)
    generated = sym_transcribe_recording(c, pcm.data(), uint32_t(samples), 12, .1f, 8.f, 0, 2.f, ids, 512, &stop);
  else if (view == SYM_REVIEW_EXTENDED || view == SYM_REVIEW_ADAPTIVE)
    generated = sym_transcribe_pruned(c, 12, .1f, 8.f, 0, 2.f, ids, 512, &stop);
  else if (view || !std::strcmp(method, "pruned"))
    generated = sym_transcribe_pruned(c, 12, .05f, 6.f, 0, 2.f, ids, 512, &stop);
  else if (!std::strcmp(method, "ranked"))
    generated = sym_transcribe_ranked(c, 12, .05f, 6.f, 0, ids, 512, &stop);
  else
    generated = sym_transcribe(c, nullptr, 0, ids, 512, &stop);
  const auto end = clock::now();
  REQUIRE(generated >= 0 && generated <= 512);
  REQUIRE(stop == SYM_EOS || (stop == SYM_TOKEN_BUDGET && generated == 512));
  if (table && !whole) {
    char contextual[4096];
    const int plain = sym_decode(model, ids, generated, decoded, sizeof(decoded));
    REQUIRE(plain >= 0);
    REQUIRE(sym_apply_spoken_phrases(c, table, nullptr, 0, .24, 3.f, contextual, sizeof(contextual)) == plain);
    REQUIRE(!std::memcmp(contextual, decoded, plain));
    const sym_phrase phrases[] = {{"松烟公园", 12}, {"John Roberts", 12}};
    REQUIRE(sym_apply_spoken_phrases(c, table, phrases, 2, .24, 3.f, contextual, sizeof(contextual)) >= 0);
  }
  const auto speech = footprint();
  sym_detach_audio(c);
  if (reader) REQUIRE(sym_attach_mandarin(c, reader, encoder) == SYM_NO_AUDIO);
  if (phrases)
    REQUIRE(sym_review_transcript(c,text,std::strlen(text),16000*35,decoded,sizeof(decoded)) == SYM_INVALID);
  if (table) {
    REQUIRE(sym_apply_spoken_phrases(c, table, nullptr, 0, .24, 3.f, nullptr, 0) == SYM_NO_AUDIO);
    sym_pronunciations_close(table);
  }
  REQUIRE(sym_transcribe(c, nullptr, 0, ids, 512, &stop) == SYM_NO_AUDIO);
  REQUIRE(sym_transcribe_ranked(c, 12, .05f, 6.f, 0, ids, 512, &stop) == SYM_NO_AUDIO);
  REQUIRE(sym_begin_keys(c, SYM_PINYIN, keys, std::strlen(keys)) == prefix);
  REQUIRE(sym_logits(c, after.data(), after.size()) == SYM_OK);
  REQUIRE(after == first);
  if (index) REQUIRE(check_suggestions(c, index) == 0);
  const auto detached = footprint();
  const auto peak = footprint(true);
  sym_spelling_close(index);
  sym_free(c);
  std::printf("{\"base\":%llu,\"keyboard\":%llu,\"spelling\":%llu,\"prepared\":%llu,\"speech\":%llu,"
              "\"peak\":%llu,\"detached\":%llu,\"samples\":%zu,\"generated\":%d,"
              "\"stop\":%d,\"english\":%d,\"total_ms\":%.1f,\"encoder_ms\":%.1f,\"decoder_ms\":%.1f}\n",
              (unsigned long long)before, (unsigned long long)keyboard, (unsigned long long)dictionary,
              (unsigned long long)prepared,
              (unsigned long long)speech, (unsigned long long)peak, (unsigned long long)detached,
              samples, generated, stop, used, std::chrono::duration<double,std::milli>(end-start).count(),
              whole ? 0. : std::chrono::duration<double,std::milli>(ready-start).count(),
              whole ? 0. : std::chrono::duration<double,std::milli>(end-ready).count());
  return 0;
}

// Use one process per run so a previous recording cannot set the peak.
static int standalone_speech(const char* path, unsigned beam, unsigned window) {
  const auto base = footprint();
  sym_aed* model = nullptr;
  REQUIRE(sym_aed_open(path, &model) == SYM_OK);
  std::vector<float> pcm;
  float block[16384];
  while (auto count = std::fread(block, sizeof(float), 16384, stdin))
    pcm.insert(pcm.end(), block, block+count);
  REQUIRE(std::feof(stdin) && pcm.size() >= 400 && pcm.size() <= UINT32_MAX);
  char output[65536];
  int stop = -1;
  const auto ready = footprint();
  const auto start = std::chrono::steady_clock::now();
  const int n = sym_aed_transcribe_windowed(model, pcm.data(), uint32_t(pcm.size()), beam,
                                           window, output, sizeof(output), &stop);
  const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  REQUIRE(n >= 0);
  const auto peak = footprint(true);
  sym_aed_close(model);
  std::printf("{\"samples\":%zu,\"beam\":%u,\"window\":%u,\"stop\":%d,\"bytes\":%d,"
              "\"seconds\":%.4f,\"base\":%llu,\"ready\":%llu,\"peak\":%llu,\"after\":%llu}\n",
              pcm.size(), beam, window, stop, n, seconds, (unsigned long long)base,
              (unsigned long long)ready, (unsigned long long)peak, (unsigned long long)footprint());
  std::fwrite(output, 1, size_t(n), stdout);
  return 0;
}

// Cancellation becomes visible on append when the first phrase starts decoding.
// Use a precisely placed 160 ms pause to exercise both sides of that boundary.
static int recording_pauses(sym_aed* model) {
  sym_aed_set_cancel_check(model, [](void*) { return 1; }, nullptr);
  auto check = [model](unsigned window, std::initializer_list<unsigned> pauses, unsigned ready,
                       uint8_t level = 0, bool expected = true) {
    constexpr size_t frame = 320;  // 10 ms of mono PCM16.
    std::vector<uint8_t> pcm(ready * frame, 0x11);
    for (auto t : pauses)
      std::fill(pcm.begin() + (t - 8) * frame, pcm.begin() + (t + 8) * frame, level);
    sym_recording* take = nullptr;
    REQUIRE(sym_recording_open_windowed(model, window, &take) == SYM_OK);
    const size_t first = std::min(1240 * frame, pcm.size() - 2);
    REQUIRE(sym_recording_append(take, pcm.data(), first) == SYM_OK);
    if (first < pcm.size() - 2)
      REQUIRE(sym_recording_append(take, pcm.data() + first, pcm.size() - 2 - first) == SYM_OK);
    REQUIRE(sym_recording_append(take, pcm.data() + pcm.size() - 2, 2) ==
            (expected ? SYM_CANCELLED : SYM_OK));
    sym_recording_close(take);
    return 0;
  };
  // A gap with 4/17 of the usual amplitude is audible but separates
  // an interior clause. Keep more context near either edge or in a short take.
  REQUIRE(check(10, {600}, 1240, 4) == 0);
  REQUIRE(check(10, {600}, 1240, 5, false) == 0);
  REQUIRE(check(10, {900}, 1240, 4, false) == 0);
  REQUIRE(check(8, {600}, 1100, 4, false) == 0);
  REQUIRE(check(10, {500}, 1240) == 0);
  REQUIRE(check(10, {1500}, 2040) == 0);
  // Prefer the later pause, but leave 3.2 s of speech even on immediate release.
  REQUIRE(check(10, {500, 980}, 1300) == 0);
  for (unsigned seconds = 6; seconds < 10; ++seconds)
    REQUIRE(check(seconds, {(seconds - 1) * 100}, (seconds + 3) * 100) == 0);
  sym_aed_set_cancel_check(model, nullptr, nullptr);
  return 0;
}

// A release can keep an in-flight clause only after the microphone
// has captured enough audio to confirm its boundary. A cancel always wins.
static int recording_release(sym_aed* model) {
  std::vector<uint8_t> pcm(10 * 32000, 0x11);
  std::fill_n(pcm.begin(), 6 * 32000, 0);
  constexpr uint32_t threshold = 1240 * 160;
  struct Release {
    uint32_t received;
    bool cancel;
    sym_recording* take = nullptr;
  };
  for (Release state : {Release{threshold - 1, false}, Release{threshold, false},
                        Release{threshold, true}}) {
    REQUIRE(sym_recording_open(model, nullptr, &state.take) == SYM_OK);
    REQUIRE(sym_recording_append(state.take, pcm.data(), pcm.size()) == SYM_OK);
    char draft[64];
    REQUIRE(sym_recording_preview(state.take, draft, sizeof(draft)) == 0);
    sym_aed_set_cancel_check(model, [](void* arg) -> int {
      const auto& r = *static_cast<const Release*>(arg);
      const auto required = sym_recording_required_samples(r.take);
      return r.cancel || !required || r.received < required;
    }, &state);
    const int rc = sym_recording_preview(state.take, draft, sizeof(draft));
    sym_aed_set_cancel_check(model, nullptr, nullptr);
    REQUIRE(rc == (state.cancel || state.received < threshold ? SYM_CANCELLED : 0));
    sym_recording_close(state.take);
  }
  return 0;
}

// Interrupt a draft while another take is still open. Mobile cancellation
// callbacks can refer to a JNI environment owned by the decoding thread.
static int interrupted_recording(sym_aed* model) {
  struct Owner {
    std::thread::id thread = std::this_thread::get_id();
    std::atomic<bool> wrong_thread{false};
  } owner;
  sym_recording *first = nullptr, *next = nullptr;
  char text[65536];
  std::vector<uint8_t> packet(2*9600);
  packet[0] = 1;
  REQUIRE(sym_recording_open_windowed(model, 8, &first) == SYM_OK);
  REQUIRE(sym_recording_append(first, nullptr, 2) == SYM_INVALID);
  REQUIRE(sym_recording_append(first, packet.data(), 1) == SYM_INVALID);
  REQUIRE(sym_recording_append(first, nullptr, 0) == SYM_OK);
  sym_aed_set_cancel_check(model, [](void* context) {
    auto& call = *static_cast<Owner*>(context);
    if (call.thread != std::this_thread::get_id()) call.wrong_thread = true;
    return 1;
  }, &owner);
  REQUIRE(sym_recording_append(first, packet.data(), 256) == SYM_OK);
  REQUIRE(sym_recording_preview(first, text, sizeof(text)) == 0);
  REQUIRE(sym_recording_append(first, packet.data()+256, packet.size()-256) == SYM_OK);
  REQUIRE(sym_recording_open(model, nullptr, &next) == SYM_OK);
  REQUIRE(sym_recording_append(next, packet.data(), 640) == SYM_OK);
  REQUIRE(sym_recording_preview(first, text, sizeof(text)) == SYM_CANCELLED);
  sym_recording_close(first);
  sym_aed_set_cancel_check(model, nullptr, nullptr);
  REQUIRE(!owner.wrong_thread);
  REQUIRE(sym_recording_append(next, packet.data()+640, packet.size()-640) == SYM_OK);
  REQUIRE(sym_recording_finish(next, text, sizeof(text)) >= 0);
  sym_recording_close(next);
  return 0;
}

// The take is read in the silence after the last word. A release then has nothing left to do,
// unless the speaker went on.
static int recording_after_speech(sym_aed* model, const std::vector<uint8_t>& pcm) {
  static int passes;
  std::vector<uint8_t> quiet(2 * 16000);
  for (size_t i = 0; i < quiet.size(); i += 2) quiet[i] = i % 3;
  auto finish = [&](bool pause, bool again, std::string& result) {
    sym_recording* take = nullptr;
    char text[65536];
    REQUIRE(sym_recording_open(model, nullptr, &take) == SYM_OK);
    REQUIRE(sym_recording_append(take, pcm.data(), pcm.size()) == SYM_OK);
    REQUIRE(sym_recording_append(take, quiet.data(), quiet.size()) == SYM_OK);
    std::string draft;
    if (pause) {
      const int n = sym_recording_preview(take, text, sizeof(text));
      REQUIRE(n > 0);
      draft.assign(text, n);
      REQUIRE(sym_recording_preview(take, text, sizeof(text)) == 0);
    }
    REQUIRE(sym_recording_append(take, quiet.data(), quiet.size()) == SYM_OK);
    if (again) REQUIRE(sym_recording_append(take, pcm.data(), pcm.size()) == SYM_OK);
    passes = 0;
    sym_aed_set_cancel_check(model, [](void*) { return ++passes, 0; }, nullptr);
    const int n = sym_recording_finish(take, text, sizeof(text));
    sym_aed_set_cancel_check(model, nullptr, nullptr);
    REQUIRE(n > 0);
    // Reading even one window asks at every layer.
    REQUIRE((passes < 4) == (pause && !again));
    if (pause && !again) REQUIRE(draft == std::string_view(text, n));
    sym_recording_close(take);
    result.assign(text, n);
    return 0;
  };
  for (bool again : {false, true}) {
    std::string early, late;
    REQUIRE(finish(true, again, early) == 0 && finish(false, again, late) == 0);
    REQUIRE(early == late);
  }
  return 0;
}

// test_mobile --both mandarin.syad voice.syav second.pcm < first.pcm
// The decoder can end at a pause in the middle of a take. Both phrases must still arrive.
static int recording_both_phrases(char** argv) {
  sym_aed* model = nullptr;
  REQUIRE(sym_aed_open(argv[2],&model)==SYM_OK);
  REQUIRE(sym_aed_attach_activity(model,argv[3])==SYM_OK);
  auto load = [](std::FILE* file) {
    std::vector<uint8_t> pcm;
    uint8_t block[4096];
    while (auto n = std::fread(block,1,sizeof(block),file)) pcm.insert(pcm.end(),block,block+n);
    return pcm;
  };
  std::FILE* file = std::fopen(argv[4],"rb");
  REQUIRE(file);
  const auto first = load(stdin), second = load(file);
  std::fclose(file);
  std::vector<uint8_t> pause(32*1200), hold(32*900);
  for (auto* quiet : {&pause,&hold})
    for (size_t i=0; i<quiet->size(); i+=2) (*quiet)[i] = i%3;
  auto transcribe = [&](std::initializer_list<const std::vector<uint8_t>*> parts, std::string& result) {
    sym_recording* take = nullptr;
    char text[65536];
    REQUIRE(sym_recording_open(model,nullptr,&take)==SYM_OK);
    for (const auto* part : parts)
      REQUIRE(sym_recording_append(take,part->data(),part->size())==SYM_OK);
    const int n = sym_recording_finish(take,text,sizeof(text));
    REQUIRE(n>0);
    sym_recording_close(take);
    result.assign(text,n);
    return 0;
  };
  std::string a, b, both;
  REQUIRE(transcribe({&first},a)==0 && transcribe({&second},b)==0);
  REQUIRE(transcribe({&first,&pause,&second,&hold},both)==0);
  REQUIRE(both.find(a)!=std::string::npos && both.find(b)!=std::string::npos);
  sym_aed_close(model);
  return 0;
}

// test_mobile --review mandarin.syad voice.syav [voice.syat speech.sydr mandarin.syma] < mono16k.pcm
static int recording_review(int argc, char** argv) {
  sym_aed* model = nullptr;
  sym_speech_router* router = nullptr;
  REQUIRE(sym_aed_open(argv[2],&model)==SYM_OK);
  REQUIRE(sym_aed_attach_activity(model,argv[3])==SYM_OK);
  REQUIRE(interrupted_recording(model)==0);
  REQUIRE(recording_pauses(model)==0);
  REQUIRE(recording_release(model)==0);
  if (argc==7) REQUIRE(sym_speech_router_open(argv[4],argv[5],argv[6],&router)==SYM_OK);
  std::vector<uint8_t> pcm;
  uint8_t block[4096];
  while (auto n = std::fread(block,1,sizeof(block),stdin)) pcm.insert(pcm.end(),block,block+n);
  REQUIRE(std::feof(stdin) && !pcm.empty());
  if (!router && pcm.size() <= 5*32000) REQUIRE(recording_after_speech(model,pcm)==0);
  // A draft uses a shorter window and a different beam. Changing the packet
  // cadence or decoding a draft must not change the final words or choices.
  enum Mode { direct, review, toolbar };
  std::string reference, choices;
  for (Mode mode : {direct,review,toolbar}) {
    sym_recording* take = nullptr;
    REQUIRE(sym_recording_open(model,router,&take)==SYM_OK);
    if (mode!=direct) sym_recording_enable_review(take);
    char output[65536];
    const size_t packet = mode==toolbar ? 640 : sizeof(block);
    for (size_t p=0; p<pcm.size(); p+=packet) {
      REQUIRE(sym_recording_append(take,pcm.data()+p,std::min(packet,pcm.size()-p))==SYM_OK);
      if (mode==toolbar && p+packet==2*9600)
        REQUIRE(sym_recording_preview(take,output,sizeof(output))>=0);
      if (mode==toolbar && !router && p+packet==10*32000) {
        // An idle turn just after a draft can read a complete clause.
        // Its exact PCM must still be available when the user releases.
        REQUIRE(sym_recording_preview(take,output,sizeof(output))>=0);
        REQUIRE(sym_recording_preview(take,output,sizeof(output))>=0);
      }
      if (mode==toolbar && router && p+packet==22*32000) {
        // The reader may still be updating while the user releases the
        // microphone. Queued packets must survive that interruption.
        REQUIRE(sym_recording_preview(take,output,sizeof(output))>=0);
        sym_aed_set_cancel_check(model, [](void*) { return 1; }, nullptr);
        const int stopped = sym_recording_preview(take,output,sizeof(output));
        sym_aed_set_cancel_check(model, nullptr, nullptr);
        REQUIRE(stopped==0 || stopped==SYM_CANCELLED);
      }
    }
    if (mode==toolbar) REQUIRE(sym_recording_preview(take,output,sizeof(output))>=0);
    const int n = sym_recording_finish(take,output,sizeof(output));
    REQUIRE(n>=0);
    if (mode==direct) reference.assign(output,n);
    else REQUIRE(std::string_view(output,n)==reference);
    const auto shown = reference+"。";
    const int bytes = sym_recording_review(take,shown.data(),shown.size(),output,sizeof(output));
    REQUIRE(bytes>=2);
    if (mode==direct) REQUIRE(std::string_view(output,bytes)=="[]");
    else if (mode==review) choices.assign(output,bytes);
    else REQUIRE(std::string_view(output,bytes)==choices);
    REQUIRE(sym_recording_review(take,shown.data(),shown.size(),output,bytes-1)==SYM_LIMIT);
    sym_recording_close(take);
  }
  sym_speech_router_close(router);
  sym_aed_close(model);
  std::fwrite(choices.data(),1,choices.size(),stdout);
  return 0;
}

int main(int argc, char** argv) {
  using clock = std::chrono::steady_clock;
  if (argc < 2) return 2;
  if ((argc==4 || argc==7) && !std::strcmp(argv[1], "--review"))
    return recording_review(argc,argv);
  if (argc == 5 && !std::strcmp(argv[1], "--both")) return recording_both_phrases(argv);
  if (argc == 5 && !std::strcmp(argv[1], "--aed"))
    return standalone_speech(argv[2], std::atoi(argv[3]), std::atoi(argv[4]));
  const char* prior = nullptr;
  if (!std::strcmp(argv[1], "--prior")) {
    if (argc < 6) return 2;
    prior = argv[2];
    argc -= 2;
    argv += 2;
  }
  if (argc == 3 && !std::strcmp(argv[1], "--phrases")) return check_phrases(argv[2]);
  if (argc == 3 && !std::strcmp(argv[1], "--spelling")) {
    sym_spelling* index = nullptr;
    REQUIRE(sym_spelling_open(argv[2], &index) == SYM_OK);
    const int result = check_readings(index);
    sym_spelling_close(index);
    return result;
  }
  const uint64_t base = footprint();
  const auto start = clock::now();
  sym_model* m = nullptr;
  REQUIRE(sym_open(argv[1], &m) == SYM_OK);
  if (argc == 4 && !std::strcmp(argv[2], "--suggest")) {
    sym_spelling* index = nullptr;
    sym_context* session = nullptr;
    REQUIRE(sym_spelling_open(argv[3], &index) == SYM_OK);
    REQUIRE(sym_create(m, 512, &session) == SYM_OK);
    if (prior) {
      REQUIRE(sym_attach_syllable_prior(session, prior) == SYM_OK);
      REQUIRE(sym_attach_syllable_prior(session, argv[3]) == SYM_FORMAT);
      REQUIRE(check_suggestions(session, index) == 0);
      REQUIRE(sym_attach_syllable_prior(session, nullptr) == SYM_OK);
    }
    const int result = check_suggestions(session, index);
    sym_spelling_close(index);
    sym_free(session);
    sym_close(m);
    return result;
  }
  if (argc == 4 || (((argc >= 5 && argc <= 9) || argc == 11 || argc == 12) && !std::strcmp(argv[4], "routed")) || ((argc >= 5 && argc <= 7) &&
                    (!std::strcmp(argv[4], "ranked") || !std::strcmp(argv[4], "pruned") ||
                     !std::strcmp(argv[4], "adaptive") || !std::strcmp(argv[4], "offset") ||
                     !std::strcmp(argv[4], "mandarin") || !std::strcmp(argv[4], "recording") || !std::strcmp(argv[4], "extended")))) {
    const int result = spoken_roundtrip(m, argv[2], argv[3], argc >= 5 ? argv[4] : "greedy",
                                        argc >= 6 ? argv[5] : nullptr, argc >= 7 ? argv[6] : nullptr,
                                        argc >= 8 ? argv[7] : nullptr, argc >= 9 ? argv[8] : nullptr,
                                        argc >= 11 ? argv[9] : nullptr, argc >= 11 ? argv[10] : nullptr,
                                        argc == 12 ? argv[11] : nullptr, prior);
    sym_close(m);
    return result;
  }
  const auto opened = clock::now();
  const uint64_t mapped = footprint();
  sym_context* c = nullptr;
  REQUIRE(sym_create(m, 512, &c) == SYM_OK);
  auto text = "松烟输入法，试试GPU、API 和 42 🎙️，廣東話。";
  uint32_t tokens[128] = {1};
  int n = sym_encode(m, text, std::strlen(text), tokens+1, 127);
  REQUIRE(n > 0 && n < 127);
  char bytes[256] = {};
  REQUIRE(sym_decode(m, tokens, n+1, bytes, sizeof(bytes)) == int(std::strlen(text)));
  REQUIRE(std::strcmp(bytes, text) == 0);
  REQUIRE(sym_forward(c, 0, tokens, n+1) == SYM_OK);
  uint32_t next;
  REQUIRE(sym_next(c, &next) == SYM_OK);
  std::vector<float> logits(24576);
  REQUIRE(sym_logits(c, logits.data(), logits.size()) == SYM_OK);
  REQUIRE(std::isfinite(logits[next]));
  uint32_t bad = 24576;
  REQUIRE(sym_forward(c, 1, &bad, 1) == SYM_INVALID);
  float a, b;
  REQUIRE(sym_score(c, 1, tokens+1, n, 0, &a) == SYM_OK);
  REQUIRE(sym_score(c, 1, tokens+1, n, 0, &b) == SYM_OK);
  REQUIRE(std::isfinite(a) && std::fabs(a-b) < 1.e-4);
  const float phrase_score = a;
  for (int layout : {SYM_PINYIN, SYM_FLYPY}) {
    for (const char* keys : {"zhong", "zhongy", "zhongyingwen", "zhongying", "wozoom"}) {
      // English text-only merges must not be used to reconstruct a key prompt.
      sym_context* full = nullptr;
      REQUIRE(sym_create(m, 512, &full) == SYM_OK);
      const int size = sym_begin_keys(c, layout, keys, std::strlen(keys));
      REQUIRE(size > 5 && size == sym_begin_keys(full, layout, keys, std::strlen(keys)));
      std::vector<float> inc(24576), fresh(24576);
      REQUIRE(sym_logits(c, inc.data(), inc.size()) == SYM_OK);
      REQUIRE(sym_logits(full, fresh.data(), fresh.size()) == SYM_OK);
      sym_free(full);
      REQUIRE(inc == fresh);
    }
  }
  REQUIRE(sym_forward(c, 0, tokens, 1) == SYM_OK);
  const uint32_t batch[] = {411, 509, 4100, 411, 509, 411, 4100, 411, 509,
                            710, 4100, 411, 509, 711, 711, 512, 4100, 4100};
  const uint32_t offsets[] = {0, 3, 5, 7, 9, 11, 15, 18, 18};
  float rank[8];
  for (int mode : {0, 1}) {
    REQUIRE(sym_rank(c, 1, batch, 18, offsets, 8, mode, rank) == SYM_OK);
    for (int j = 0; j < 8; ++j) {
      REQUIRE(sym_score(c, 1, batch+offsets[j], offsets[j+1]-offsets[j], mode, &a) == SYM_OK);
      REQUIRE(std::fabs(a-rank[j]) < 1.e-4);
    }
  }
  uint32_t proposal[17]{};
  REQUIRE(sym_forward(c, 0, tokens, 1) == SYM_OK);
  int count = sym_generate(c, proposal, 16, &a);
  REQUIRE(count >= 0);
  if (count < 16) proposal[count++] = 2;
  REQUIRE(sym_score(c, 1, proposal, count, 1, &b) == SYM_OK);
  REQUIRE(std::isfinite(a) && std::fabs(a-b) < 1.e-4);
  REQUIRE(sym_forward(c, 0, tokens, 1) == SYM_OK);
  const uint64_t warm = footprint();
  uint32_t output[4*16], lengths[4];
  float scores[4];
  REQUIRE(sym_keyboard_beam(c, 1, 16, 0.f, output, lengths, scores) == 1);
  REQUIRE(std::equal(output, output+lengths[0], proposal));
  REQUIRE(std::fabs(scores[0]-b) < 1.e-4);
  REQUIRE(sym_keyboard_beam(c, 4, 16, 0.f, output, lengths, scores) == 4);
  for (int j = 0; j < 4; ++j) {
    int limit = lengths[j];
    if (limit < 16) output[j*16 + limit++] = 2;
    REQUIRE(sym_score(c, 1, output+j*16, limit, 1, &a) == SYM_OK);
    REQUIRE(std::fabs(scores[j]-a) < 1.e-4);
  }
  uint32_t wo, men;
  REQUIRE(sym_encode(m, "我", 3, &wo, 1) == 1);
  REQUIRE(sym_encode(m, "们", 3, &men, 1) == 1);
  sym_reading readings[] = {{wo, "e"}, {men, "men"}, {wo, "wo"}};
  sym_readings* phones = nullptr;
  REQUIRE(sym_create_readings(SYM_PINYIN, readings, 3, &phones) == SYM_OK);
  for (const char* input : {"women", "wmoen", "wmen", "wimen"}) {
    const auto len = std::strlen(input);
    const int prefix = sym_begin_keys(c, SYM_PINYIN, input, len);
    REQUIRE(prefix > 0);
    REQUIRE(sym_match_keys(c, phones, input, len, 100.f, 4, 16, 0, output, lengths, scores) > 0);
    REQUIRE(lengths[0] == 2 && output[0] == wo && output[1] == men);
    output[2] = 2;
    REQUIRE(sym_score(c, prefix, output, 3, 1, &b) == SYM_OK);
    REQUIRE(std::fabs(scores[0]-b) < 1.e-4);
  }
  REQUIRE(sym_match_keys(c, phones, "w0", 2, 1.f, 1, 8, 0, output, lengths, scores) == SYM_INVALID);
  sym_free_readings(phones);
  REQUIRE(sym_forward(c, 0, tokens, 1) == SYM_OK);
  std::vector<double> times;
  for (int i = 1; i < 512; ++i) {
    const auto step = clock::now();
    REQUIRE(sym_forward(c, i, tokens+1+(i%n), 1) == SYM_OK);
    times.push_back(std::chrono::duration<double, std::milli>(clock::now()-step).count());
  }
  REQUIRE(sym_forward(c, 512, tokens, 1) == SYM_LIMIT);
  const uint64_t full = footprint();
  REQUIRE(sym_forward(c, 0, tokens, n+1) == SYM_OK);
  int kept = sym_keyboard_beam(c, 4, 16, 3.f, output, lengths, scores);
  REQUIRE(kept >= 1 && kept <= 4);

  std::sort(times.begin(), times.end());
  double audio_ms = 0.;
  uint64_t active = 0, detached = 0;
  if (argc == 3) {
    std::vector<float> pcm(16000*35);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = .15f*std::sin(i*.074f);
    REQUIRE(sym_prepare_audio(c, pcm.data(), pcm.size()) == SYM_NO_AUDIO);
    REQUIRE(sym_attach_audio(c, argv[2]) == SYM_OK);
    REQUIRE(sym_prepare_audio(c, pcm.data(), pcm.size()+1) == SYM_LIMIT);
    const auto begin = clock::now();
    REQUIRE(sym_prepare_audio(c, pcm.data(), pcm.size()) == SYM_OK);
    audio_ms = std::chrono::duration<double, std::milli>(clock::now()-begin).count();
    uint32_t prompt[] = {1, 6, 8, 7, 20};
    REQUIRE(sym_forward(c, 0, prompt, 5) == SYM_OK);
    for (int i = 5; i < 64; ++i) {
      uint32_t token = 0;
      REQUIRE(sym_next(c, &token) == SYM_OK);
      REQUIRE(sym_forward(c, i, &token, 1) == SYM_OK);
    }
    active = footprint();
    int reason;
    uint32_t speech_ids[32];
    int produced = sym_transcribe(c, nullptr, 0, speech_ids, 32, &reason);
    REQUIRE(produced >= 0 && produced <= 32);
    REQUIRE(reason == (produced == 32 ? SYM_TOKEN_BUDGET : SYM_EOS));
    uint32_t paths[4*512];
    int stops[4];
    // Only autoregressive models accept prompt strings and a generative beam.
    const int ranked = sym_transcribe_pruned(c, 12, .05f, 6.f, 0, 2.f, paths, 512, &stops[0]);
    const bool ctc = ranked != SYM_INVALID;
    if (ctc) {
      REQUIRE(ranked >= 0 && ranked <= 512);
      REQUIRE(stops[0] == (ranked == 512 ? SYM_TOKEN_BUDGET : SYM_EOS));
      REQUIRE(sym_transcribe_beam(c, nullptr, 0, 1, 32, 0.f, paths, lengths, scores, stops) == SYM_INVALID);
    } else {
      REQUIRE(sym_transcribe_beam(c, nullptr, 0, 1, 32, 0.f, paths, lengths, scores, stops) == 1);
      REQUIRE(lengths[0] == uint32_t(produced) && stops[0] == reason);
      REQUIRE(std::equal(paths, paths + produced, speech_ids));
      REQUIRE(sym_transcribe_beam(c, nullptr, 0, 4, 512, 0.f, paths, lengths, scores, stops) == 4);
      for (int j = 0; j < 4; ++j) {
        REQUIRE(lengths[j] <= 498 && std::isfinite(scores[j]));
        REQUIRE(stops[j] == (lengths[j] == 498 ? SYM_DURATION_BUDGET : SYM_EOS));
      }
    }
    REQUIRE(sym_begin_keys(c, SYM_PINYIN, "pin", 3) > 0);
    REQUIRE(sym_transcribe(c, nullptr, 0, speech_ids, 32, &reason) == SYM_NO_AUDIO);
    REQUIRE(sym_transcribe_beam(c, nullptr, 0, 4, 32, 0.f, paths, lengths, scores, stops) == SYM_NO_AUDIO);
    REQUIRE(sym_forward(c, 0, tokens, n+1) == SYM_OK);
    std::vector<float> after(24576);
    REQUIRE(sym_logits(c, after.data(), after.size()) == SYM_OK);
    REQUIRE(after == logits);
    REQUIRE(sym_prepare_audio(c, pcm.data(), 16000+415) == SYM_OK);
    produced = sym_transcribe(c, "Songyan", 7, speech_ids, 32, &reason);
    if (ctc) {
      REQUIRE(produced == SYM_INVALID);
      int count = sym_transcribe_pruned(c, 12, .05f, 6.f, 0, 2.f, paths, 512, &stops[0]);
      REQUIRE(count >= 0);
      uint32_t one_shot[512];
      REQUIRE(sym_transcribe_recording(c, pcm.data(), 16000+415, 12, .05f, 6.f, 0, 2.f,
                                        one_shot, 512, &reason) == count);
      REQUIRE(std::equal(paths, paths+count, one_shot) && reason == stops[0]);
      pcm.push_back(0.f);
      count = sym_transcribe_recording(c, pcm.data(), uint32_t(pcm.size()), 12, .05f, 6.f, 0, 2.f,
                                       one_shot, 512, &reason);
      REQUIRE(count >= 0 && reason == SYM_EOS);
      int english = -1;
      REQUIRE(sym_transcribe_routed(c, pcm.data(), uint32_t(pcm.size()), 12, .05f, 6.f, 2.f,
                                     paths, 512, &reason, &english) == count);
      REQUIRE(!english && reason == SYM_EOS && std::equal(paths, paths+count, one_shot));
      if (sym_prepare_audio_reviewed(c, pcm.data(), 16000, SYM_REVIEW_EXTENDED) == SYM_OK) {
        sym_clear_audio(c);
        REQUIRE(sym_transcribe_routed(c, pcm.data(), 16000, 12, .1f, 8.f, 2.f,
                                       paths, 512, &reason, &english) >= 0);
        REQUIRE(!english && reason == SYM_EOS);
      }
      REQUIRE(sym_transcribe(c, nullptr, 0, speech_ids, 32, &reason) == SYM_NO_AUDIO);
    } else {
      REQUIRE(produced >= 0 && produced <= 23);
      REQUIRE(reason == (produced == 23 ? SYM_DURATION_BUDGET : SYM_EOS));
    }
    sym_detach_audio(c);
    REQUIRE(sym_forward(c, 0, tokens, n+1) == SYM_OK);
    REQUIRE(sym_logits(c, after.data(), after.size()) == SYM_OK);
    REQUIRE(after == logits);
    detached = footprint();
  }
  std::printf("{\"open_ms\":%.4f,\"next\":%u,\"score\":%.5f,\"step_ms_p50\":%.4f,"
              "\"step_ms_p95\":%.4f,\"base\":%llu,\"mapped\":%llu,\"warm\":%llu,\"full_512\":%llu,"
              "\"audio_35s_ms\":%.3f,\"active\":%llu,\"detached\":%llu,\"peak\":%llu}\n",
              std::chrono::duration<double, std::milli>(opened-start).count(), next, phrase_score,
              times[times.size()/2], times[times.size()*95/100],
              (unsigned long long)base, (unsigned long long)mapped, (unsigned long long)warm,
              (unsigned long long)full, audio_ms,
              (unsigned long long)active, (unsigned long long)detached, (unsigned long long)footprint(true));
  sym_free(c);
  sym_close(m);
  return 0;
}
