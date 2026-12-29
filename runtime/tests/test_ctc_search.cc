#include "../src/ctc_evidence.h"
#include "../src/ctc_prefix.h"
#include "../src/ctc_choices.h"
#include "../src/ctc_words.h"
#include <array>
#include <cstdio>
#include <map>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "Failure on line %d\n", __LINE__); return 1; } } while (0)

using namespace songyan::mobile::ctc;

int main() {
  // Direct enumeration covers repeated syllables, trailing blanks and
  // incomplete prefixes. Every column contains a frame's log probability.
  {
    constexpr int frames = 4;
    const float prob[3][frames] = {
        {.4f,.3f,.5f,.2f}, {.3f,.5f,.1f,.7f}, {.3f,.2f,.4f,.1f}};
    float logp[3][frames];
    for (int label=0; label<3; ++label)
      for (int t=0; t<frames; ++t) logp[label][t] = std::log(prob[label][t]);
    std::map<Tokens, float> finished, partial;
    for (int i=0; i<81; ++i) {
      int code = i, last = 0;
      Tokens collapsed;
      float probability = 1.f;
      for (int t=0; t<frames; ++t) {
        int id = code%3;
        code /= 3;
        probability *= prob[id][t];
        if (id && last != id) collapsed.push_back(id);
        last = id;
      }
      finished[collapsed] += probability;
      for (;;) {
        partial[collapsed] += probability;
        if (collapsed.empty()) break;
        collapsed.pop_back();
      }
    }
    for (const auto& [labels, probability] : partial) {
      Prefix path(logp[0]);
      uint32_t last = 0;
      for (auto id : labels) {
        const float score = path.score(logp[id], last == id);
        path = path.extend(logp[id], logp[0], last == id);
        CHECK(std::abs(path.log_mass()-score) < 1.e-5f);
        last = id;
      }
      CHECK(std::abs(std::exp(path.log_mass())-probability) < 1.e-5f);
      CHECK(std::abs(std::exp(path.end())-finished[labels]) < 1.e-5f);
    }
  }
  // Local alternatives can disagree on a filler at the beginning, a
  // homophone in the middle and a word at the end of the same utterance.
  {
    const Tokens a{5,7,8,9,10}, b{6,5,7,11,9};
    const Tokens punctuated{6,5,7,20,11,9,21}, positions{0,1,2,4,5};
    auto edits = differences(a,b);
    CHECK(edits.size() == 3);
    CHECK(combine(a,punctuated,positions,edits,std::array<uint8_t,3>{1,0,0}) ==
          Tokens({6,5,7,20,8,9,10,21}));
    CHECK(combine(a,punctuated,positions,edits,std::array<uint8_t,3>{0,1,1}) ==
          Tokens({5,7,20,11,9,21}));
    CHECK(combine(a,punctuated,positions,edits,std::array<uint8_t,3>{0,0,0}) == a);
    CHECK(combine(a,punctuated,positions,edits,std::array<uint8_t,3>{1,1,1}) == punctuated);
    CHECK(differences(a,a).empty());
  }
  // A Mandarin paragraph containing "GPU" used to bypass the reader
  // entirely, including when it spanned several audio windows.
  constexpr std::array<float,4> mandarin{.52f,.45f,.02f,.01f};
  CHECK(mandarin_with_acronyms(mandarin, 93, 3, true));
  CHECK(!mandarin_with_acronyms(mandarin, 14, 3, false));
  CHECK(!mandarin_with_acronyms(mandarin, 40, 17, true));
  CHECK(!mandarin_with_acronyms({.23f,.19f,.55f,.03f}, 93, 3, true));
  CHECK(mandarin_with_acronyms({.44f,.42f,.02f,.12f}, 93, 3, true, true));
  CHECK(!mandarin_with_acronyms({.44f,.42f,.02f,.12f}, 93, 3, true));
  CHECK(!mandarin_window({.30f,.38f,.02f,.30f}, true));
  {
    ReadingConfidence partial;
    partial.add(6.5f,.1f,160);
    partial.add(4.f,.3f,20);
    CHECK(partial.clear());
    partial.add(5.f,.1f,100);
    CHECK(!partial.clear());
    ReadingConfidence ambiguous;
    ambiguous.add(7.f,.1f,50);
    ambiguous.add(7.f,.3f,65);
    CHECK(!ambiguous.clear());
  }
  CHECK(keep_words("请把 P 项的答案写完","请把 T 项的答案写完",false,true) == "请把 T 项的答案写完");
  CHECK(keep_words("请把 P 项的答案写完","请把 T 项的答案写完",false,false) == "请把 P 项的答案写完");
  CHECK(keep_words("打开 Zoom 参加会议","打开宗参加会议",false,true) == "打开 Zoom 参加会议");
  CHECK(keep_words("打开 Zoom 办公时间","打开 Zoom 的办公时间",false,true) == "打开 Zoom 的办公时间");
  CHECK(keep_words("修好 A 机再看第25页","修好 B 机再看第二十五页",true,true) == "修好 B 机再看第25页");
  CHECK(written_number("2024","二〇二四") == "2024");
  CHECK(written_number("，2024","，二零二四") == "，2024");
  CHECK(written_number("25","二十五") == "25");
  CHECK(written_number("103","一百零三") == "103");
  CHECK(written_number("15","一十五万") == "一十五万");
  CHECK(written_number("2024","二零二三") == "二零二三");
  CHECK(written_number("3","三") == "三");
  CHECK(written_number("26","一百二十六") == "一百二十六");
  CHECK(written_number("10.5","十点五") == "十点五");
  // A single-view blank can occur inside a word on the shifted grid.
  std::vector<Frame> primary(184), shifted(189);
  primary[44].blank = 18.f;
  shifted[48].blank = 15.f;
  primary[60].blank = 9.f;
  shifted[62].blank = 11.f;
  primary[129].blank = 13.f;
  shifted[132].blank = 17.f;
  auto ranges = review_blocks(primary, shifted);
  CHECK(ranges.size() == 3);
  CHECK(ranges[0].count == 60 && ranges[0].offset_count == 62);
  CHECK(ranges[1].begin == 61 && ranges[1].count == 68);
  CHECK(ranges[1].offset_begin == 63 && ranges[1].offset_count == 69);
  CHECK(ranges[2].begin == 130 && ranges[2].count == 54);
  CHECK(ranges[2].offset_begin == 133 && ranges[2].offset_count == 56);
  shifted[62].blank = shifted[132].blank = 0.f;
  CHECK(review_blocks(primary, shifted).size() == 1);

  // The same token can fire at a different frame near each window boundary.
  // There is one audible token in the overlap and a second after the join.
  std::vector<Frame> early(120), late(120);
  for (auto* seq : {&early, &late}) for (auto& frame : *seq) {
    frame.blank = 11.f;
    frame.weights.fill(-INFINITY);
    frame.weights[0] = 0;
    frame.ids[0] = 7;
  }
  early[79].blank = late[41].blank = late[107].blank = -11.f;
  join_window(early, late, 80);
  CHECK(early.size() == 160);
  CHECK((search(early, 4).front().tokens == Tokens{7, 7}));

  // Two identical symbols can be distinct only with a blank between them.
  const float probs[3][3] = {{.1f, .8f, .1f}, {.6f, .3f, .1f}, {.1f, .7f, .2f}};
  std::array<Frame, 3> frames{};
  for (int t = 0; t < 3; ++t) {
    auto& row = frames[t];
    row.blank = std::log(probs[t][0]);
    row.ids = {1, 2};
    row.weights.fill(-INFINITY);
    for (int k = 0; k < 2; ++k) row.weights[k] = std::log(probs[t][k+1]);
  }
  std::map<Tokens, float> mass;
  for (uint32_t i = 0; i < 27; ++i) {
    Tokens output;
    uint32_t prev = 0, code = i;
    float p = 1.f;
    for (int t = 0; t < 3; ++t) {
      const auto symbol = code%3;
      p *= probs[t][symbol];
      if (symbol && symbol != prev) output.push_back(symbol);
      prev = symbol;
      code /= 3;
    }
    mass[output] += p;
  }
  const auto paths = search(frames, 32);
  CHECK(paths.size() == mass.size());
  for (const auto& path : paths) {
    CHECK(std::abs(mass.at(path.tokens)-std::exp(path.score)) < .000001f);
  }
  // The cheapest path may collect probability from several blank alignments.
  // Subtract the best nonblank, as the mobile output projection does.
  auto relative = frames;
  for (auto& row : relative) {
    float best = row.weights[0];
    row.blank -= best;
    for (auto& p : row.weights) p -= best;
  }
  for (const auto& path : review_paths({relative.begin(), relative.end()}, 12)) {
    const double want = -std::log(mass.at(path.tokens))/std::max<size_t>(1, path.tokens.size());
    CHECK(std::abs(path_cost(relative, path)-want) < .00001);
  }
  float scale = 0.f;
  for (const auto& f : frames) scale += std::max(f.blank, f.weights[0]);
  for (const auto& [labels, p] : mass)
    CHECK(std::abs(std::exp(support(frames, labels)+scale)-p) < .000001f);
  std::vector<Span> aligned;
  CHECK(std::isfinite(support(frames, Tokens{1, 1}, &aligned)));
  CHECK(aligned[0].first == 0 && aligned[0].end == 1 && aligned[1].first == 2);
  CHECK(plausible(frames, aligned, 0, 2, Tokens{1, 1}, 3.f));
  CHECK(!plausible(frames, aligned, 0, 1, Tokens{1, 1}, 3.f));
  CHECK(!plausible(frames, aligned, 0, 2, Tokens{2, 4}, 3.f));
  CHECK(segments(frames, 2, 1).size() == 1);
  frames[1].blank = 6.f;
  auto blocks = segments(frames, 2, 1);
  CHECK(blocks.size() == 2);
  CHECK(blocks[0][0].tokens == Tokens{1});
  CHECK(blocks[1][0].tokens == Tokens{1});
  // A choice in the middle of a word needs evidence from both neighbors.
  const uint32_t starts[] = {0, 4, 10};
  WordTable words{starts, "\xff" "cat" "\xff" "hello", .5f, 1.5f};
  CHECK(words.valid());
  std::vector<std::vector<Choice>> chunks = {
    {{"你好", 0.f, nullptr}}, {{" He", 0.f, nullptr}},
    {{"r", 0.f, nullptr}, {"ll", -.6f, nullptr}},
    {{"o", 0.f, nullptr}}, {{"呀", 0.f, nullptr}}, {{" car", 0.f, nullptr}, {" cat", -.7f, nullptr}}
  };
  CHECK(words.choose(chunks) == std::vector<size_t>({0, 0, 1, 0, 0, 1}));
  chunks[2][1].score = -5.f;
  CHECK(words.choose(chunks) == std::vector<size_t>({0, 0, 0, 0, 0, 1}));
  // The keyboard can prefer a different script from the top acoustic choice.
  CHECK(words.choose({{{" cat", 0.f, nullptr}, {"看", .1f, nullptr}}})[0] == 1);
  CHECK(words.choose({{{"看", 0.f, nullptr}, {" car", .1f, nullptr}}})[0] == 1);
  CHECK(words.choose({{{"买 car", 0.f, nullptr}, {"卖 cat", -.2f, nullptr},
                       {"买 cat", -.3f, nullptr}}})[0] == 2);
  words.data.remove_suffix(2);
  CHECK(!words.valid());
  return 0;
}
