// Unit tests for the librime-free helpers in rime-plugin/src/songyan_lm_typo.h.
#include "../src/songyan_lm_typo.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace songyan_lm;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

bool Near(float a, float b, float eps = 1e-5f) { return std::fabs(a - b) <= eps; }

bool HasNeighbor(char ch, char nb, float* dist = nullptr) {
  for (const auto& n : GetQwertyNeighbors(ch)) {
    if (n.key == nb) {
      if (dist) *dist = n.dist;
      return true;
    }
  }
  return false;
}

// Lexicon built from the static syllable list, standing in for the dictionary.
RepairLexicon TestLexicon() {
  RepairLexicon lex;
  const auto& t = GetStaticPinyinTables();
  lex.full_syllables = t.full_syls;
  for (uint32_t code : t.flypy_codes) lex.flypy_codes.emplace(code, -1.0f);
  return lex;
}

bool ContainsRepair(const std::vector<KeyRepair>& r, const std::string& keys) {
  for (const auto& k : r) {
    if (k.keys == keys) return true;
  }
  return false;
}

void TestKeyGeometry() {
  float r = 0, c = 0;
  CHECK(GetQwertyKeyCenter('q', r, c) && Near(r, 0) && Near(c, 0));
  CHECK(GetQwertyKeyCenter('a', r, c) && Near(r, 1) && Near(c, 0.35f));
  CHECK(GetQwertyKeyCenter('m', r, c) && Near(r, 2) && Near(c, 6.85f));
  CHECK(!GetQwertyKeyCenter('A', r, c));
  CHECK(!GetQwertyKeyCenter('1', r, c));

  float d = 0;
  CHECK(HasNeighbor('d', 's', &d) && Near(d, 1.0f));
  CHECK(HasNeighbor('d', 'f', &d) && Near(d, 1.0f));
  CHECK(HasNeighbor('d', 'e'));
  CHECK(HasNeighbor('d', 'x'));
  CHECK(!HasNeighbor('d', 'd'));
  CHECK(!HasNeighbor('d', 'g'));
  CHECK(!HasNeighbor('q', 'p'));
  CHECK(GetQwertyNeighbors('#').empty());
  for (char ch = 'a'; ch <= 'z'; ++ch) {
    const auto& nbs = GetQwertyNeighbors(ch);
    CHECK(!nbs.empty());
    for (size_t i = 0; i < nbs.size(); ++i) {
      CHECK(nbs[i].dist <= kQwertyNeighborMaxDist);
      if (i > 0) CHECK(nbs[i - 1].dist <= nbs[i].dist);
      CHECK(HasNeighbor(nbs[i].key, ch));  // Symmetric.
    }
  }
}

void TestTouchAdjustedDist() {
  // No offset: squared key-centre distance, so a horizontal neighbour costs exactly 1.0.
  CHECK(Near(TouchAdjustedNeighborDist('d', 'f', 1.0f, 0, 0), 1.0f));
  float d = 0;
  HasNeighbor('d', 'e', &d);
  CHECK(Near(TouchAdjustedNeighborDist('d', 'e', d, 0, 0), d * d));
  // Touch slid toward the neighbour: cheaper; away from it: dearer; clamped to [0.25, 2].
  const float toward = TouchAdjustedNeighborDist('d', 'f', 1.0f, 0.4f, 0);
  const float away = TouchAdjustedNeighborDist('d', 'f', 1.0f, -0.4f, 0);
  CHECK(Near(toward, 0.25f));  // (0.6^2 - 0.4^2) = 0.2 -> clamped up.
  CHECK(Near(away, 1.4f * 1.4f - 0.16f));
  CHECK(toward < 1.0f && away > 1.0f);
  CHECK(Near(TouchAdjustedNeighborDist('a', 'l', 8.0f, 0.75f, 0.75f), 2.0f));
  // Vertical offset favours the key in that direction.
  CHECK(TouchAdjustedNeighborDist('d', 'e', d, 0, -0.4f) < TouchAdjustedNeighborDist('d', 'x', d, 0, -0.4f));
  // Unknown keys fall back to the squared static distance.
  CHECK(Near(TouchAdjustedNeighborDist('1', 'f', 1.2f, 0.3f, 0.3f), 1.44f));
}

void TestFlypy() {
  CHECK(CanonicalSyllableToFlypy("a") == "aa");
  CHECK(CanonicalSyllableToFlypy("ang") == "ah");
  CHECK(CanonicalSyllableToFlypy("er") == "er");
  CHECK(CanonicalSyllableToFlypy("shi") == "ui");
  CHECK(CanonicalSyllableToFlypy("chuang") == "il");
  CHECK(CanonicalSyllableToFlypy("zhong") == "vs");
  CHECK(CanonicalSyllableToFlypy("xiong") == "xs");
  CHECK(CanonicalSyllableToFlypy("liu") == "lq");
  CHECK(CanonicalSyllableToFlypy("lve") == "lt");
  CHECK(CanonicalSyllableToFlypy("kuai") == "kk");
  CHECK(CanonicalSyllableToFlypy("") == "");
  CHECK(CanonicalSyllableToFlypy("zzz") == "");
}

void TestPackAndParse() {
  CHECK(PackKeys("") == 0);
  CHECK(PackKeys("abcdefg") == 0);
  CHECK(PackKeys("aB") == 0);
  CHECK(PackKeys("a") != PackKeys("aa"));
  CHECK(PackKeys("ab") != PackKeys("ba"));
  const auto& t = GetStaticPinyinTables();
  CHECK(t.full_syls.size() == 415);
  CHECK(StaticFullPinyinMinSyls("xian", t.full_syls) == 1);
  CHECK(StaticFullPinyinMinSyls("nihao", t.full_syls) == 2);
  CHECK(StaticFullPinyinMinSyls("nihx", t.full_syls) == 0);
  CHECK(StaticFullPinyinMaxFwd("nihx", t.full_syls) == 2);  // "ni", then "hx" is unreachable.

  CHECK(ClassifyInputParse("nihao", Layout::kFullPinyin) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("nihaozh", Layout::kFullPinyin) == InputParseKind::kIncompleteTrailing);
  CHECK(ClassifyInputParse("kuaidkgui", Layout::kFullPinyin) == InputParseKind::kBroken);
  CHECK(ClassifyInputParse("nihng", Layout::kFullPinyin) == InputParseKind::kBroken);
  CHECK(ClassifyInputParse("nihao", Layout::kOther) == InputParseKind::kOther);
  CHECK(ClassifyInputParse("n", Layout::kFullPinyin) == InputParseKind::kOther);
  CHECK(ClassifyInputParse("ni hao", Layout::kFullPinyin) == InputParseKind::kOther);
  CHECK(ClassifyInputParse(std::string(49, 'a'), Layout::kFullPinyin) == InputParseKind::kOther);
  CHECK(ClassifyInputParse("nihc", Layout::kFlypy) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("nihcx", Layout::kFlypy) == InputParseKind::kIncompleteTrailing);
  CHECK(ClassifyInputParse("nizqhc", Layout::kFlypy) == InputParseKind::kBroken);  // "zq" invalid.

  // Regression checks: lue/nue remain valid full-pinyin syllables and prefixes.
  CHECK(t.full_syls.count(PackKeys("lue")) == 1);
  CHECK(t.full_syls.count(PackKeys("nue")) == 1);
  CHECK(t.full_prefixes.count(PackKeys("lu")) == 1);
  CHECK(t.full_prefixes.count(PackKeys("nu")) == 1);
  CHECK(StaticFullPinyinMinSyls("lue", t.full_syls) == 1);
  CHECK(StaticFullPinyinMinSyls("nue", t.full_syls) == 1);
  CHECK(ClassifyInputParse("lue", Layout::kFullPinyin) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("nue", Layout::kFullPinyin) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("lueduo", Layout::kFullPinyin) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("nuedai", Layout::kFullPinyin) == InputParseKind::kCleanComplete);

  // Regression checks: LayoutForSchema() parity across known and unknown schemas.
  CHECK(LayoutForSchema("songyan_pinyin") == Layout::kFullPinyin);
  CHECK(LayoutForSchema("songyan_flypy") == Layout::kFlypy);
  CHECK(LayoutForSchema("songyan_double_pinyin") == Layout::kZiranma);
  CHECK(LayoutForSchema("songyan_mspy") == Layout::kMspy);
  CHECK(LayoutForSchema("songyan_abc") == Layout::kOther);
  CHECK(LayoutForSchema("songyan_sogou") == Layout::kOther);
  CHECK(LayoutForSchema("songyan_ziguang") == Layout::kOther);
  CHECK(LayoutForSchema("songyan_jyutping") == Layout::kOther);
  CHECK(LayoutForSchema("luna_pinyin") == Layout::kOther);
  CHECK(LayoutForSchema("") == Layout::kOther);

  // Regression checks: DoublePinyinAlt remains restricted to MSPY (no j/q/x/y+v for Xiaohe/Ziranma).
  CHECK(CanonicalSyllableToDoublePinyinAlt("lve", Layout::kMspy) == "lt");
  CHECK(CanonicalSyllableToDoublePinyinAlt("nve", Layout::kMspy) == "nt");
  CHECK(CanonicalSyllableToDoublePinyinAlt("ju", Layout::kFlypy).empty());
  CHECK(CanonicalSyllableToDoublePinyinAlt("qu", Layout::kZiranma).empty());
  CHECK(CanonicalSyllableToDoublePinyinAlt("nve", Layout::kFlypy).empty());
  CHECK(CanonicalSyllableToDoublePinyinAlt("nve", Layout::kZiranma).empty());
}

void TestTouchTrace() {
  uint32_t seq = 0;
  char ch = 0;
  float dx = 0, dy = 0;
  CHECK(ParseTouchProperty("17:d:30,-20", seq, ch, dx, dy) && seq == 17 && ch == 'd' &&
        Near(dx, 0.3f) && Near(dy, -0.2f));
  CHECK(ParseTouchProperty("f:-90,100", seq, ch, dx, dy) && seq == 0 && ch == 'f' &&
        Near(dx, -kTouchOffsetClamp) && Near(dy, kTouchOffsetClamp));
  CHECK(!ParseTouchProperty("17:D:1,2", seq, ch, dx, dy));
  CHECK(!ParseTouchProperty("17:d:x,2", seq, ch, dx, dy));
  CHECK(!ParseTouchProperty("d:12", seq, ch, dx, dy));
  CHECK(!ParseTouchProperty("", seq, ch, dx, dy));

  // "kuaidkgui": every key tapped except the 'a' (index 2, e.g. a long-press or hardware key).
  const std::string input = "kuaidkgui";
  std::vector<TouchSample> trace;
  for (uint32_t i = 0; i < input.size(); ++i) {
    if (i == 2) continue;
    RecordTouchSample(trace, {i + 1, i, input[i], 0.01f * static_cast<float>(i), 0.0f});
  }
  CHECK(LookupTouchOffset(trace, input, 5, dx, dy) && Near(dx, 0.05f));
  CHECK(!LookupTouchOffset(trace, input, 2, dx, dy));  // The hole falls back to static.
  CHECK(LookupTouchOffset(trace, input, 3, dx, dy) && Near(dx, 0.03f));  // Later keys still align.
  CHECK(!LookupTouchOffset(trace, input, 99, dx, dy));

  // Backspace twice: samples of deleted keys go; retyping replaces the stale position.
  TrimTouchTrace(trace, 7);
  CHECK(!LookupTouchOffset(trace, "kuaidkg", 7, dx, dy));
  CHECK(LookupTouchOffset(trace, "kuaidkg", 6, dx, dy));
  RecordTouchSample(trace, {50, 7, 'x', 0.5f, 0.0f});
  CHECK(LookupTouchOffset(trace, "kuaidkgx", 7, dx, dy) && Near(dx, 0.5f));
  // A character mismatch (edit shifted the key) is a hole, not a wrong offset.
  CHECK(!LookupTouchOffset(trace, "kuaidkgy", 7, dx, dy));
  // Inserting mid-composition drops samples at and after the caret.
  RecordTouchSample(trace, {51, 3, 'q', 0.1f, 0.1f});
  CHECK(!LookupTouchOffset(trace, "kuaqidkgx", 5, dx, dy));
  CHECK(LookupTouchOffset(trace, "kuaqidkgx", 3, dx, dy));
  CHECK(LookupTouchOffset(trace, "kuaqidkgx", 1, dx, dy));
  // Positions past the cap are ignored.
  const size_t before = trace.size();
  RecordTouchSample(trace, {52, static_cast<uint32_t>(kMaxTouchPositions), 'a', 0, 0});
  CHECK(trace.size() == before);
}

void TestRepairGenerator() {
  const RepairLexicon lex = TestLexicon();
  const std::vector<TouchSample> no_touch;

  // Clean or non-pinyin input produces nothing.
  CHECK(GenerateKeyRepairs("kuaidigui", Layout::kFullPinyin, lex, no_touch).empty());
  CHECK(GenerateKeyRepairs("kuaidkgui", Layout::kOther, lex, no_touch).empty());
  CHECK(GenerateKeyRepairs("ab", Layout::kFullPinyin, lex, no_touch).empty());
  CHECK(GenerateKeyRepairs("kuai dkgui", Layout::kFullPinyin, lex, no_touch).empty());

  // Neighbour substitution k->i repairs "kuaidkgui".
  auto r = GenerateKeyRepairs("kuaidkgui", Layout::kFullPinyin, lex, no_touch);
  CHECK(!r.empty() && r.size() <= kMaxKeyRepairs);
  CHECK(ContainsRepair(r, "kuaidigui"));
  for (size_t i = 1; i < r.size(); ++i) CHECK(!r[i].keys.empty());
  // Deterministic.
  auto r2 = GenerateKeyRepairs("kuaidkgui", Layout::kFullPinyin, lex, no_touch);
  CHECK(r.size() == r2.size());
  for (size_t i = 0; i < r.size() && i < r2.size(); ++i) CHECK(r[i].keys == r2[i].keys);

  // Touch toward 'i' makes that substitution cheaper than with no touch data.
  std::vector<TouchSample> touch = {{1, 5, 'k', -0.45f, -0.4f}};
  auto rt = GenerateKeyRepairs("kuaidkgui", Layout::kFullPinyin, lex, touch);
  float cost_static = -1, cost_touch = -1;
  for (const auto& k : r) if (k.keys == "kuaidigui") cost_static = k.cost;
  for (const auto& k : rt) if (k.keys == "kuaidigui") cost_touch = k.cost;
  CHECK(cost_static > 0 && cost_touch > 0 && cost_touch < cost_static);

  // "bieu" (intended "biru", slipped r->e) is broken because trailing "u" cannot start a syllable;
  // touch bias toward 'r' vs 'w' steers the substitution cost accordingly.
  CHECK(ClassifyInputParse("bieu", Layout::kFullPinyin) == InputParseKind::kBroken);
  auto bieu_static = GenerateKeyRepairs("bieu", Layout::kFullPinyin, lex, no_touch);
  CHECK(ContainsRepair(bieu_static, "biru"));
  CHECK(ContainsRepair(bieu_static, "biwu"));
  auto bieu_right = GenerateKeyRepairs("bieu", Layout::kFullPinyin, lex, {{2, 2, 'e', 0.45f, 0.0f}});
  auto bieu_left = GenerateKeyRepairs("bieu", Layout::kFullPinyin, lex, {{3, 2, 'e', -0.45f, 0.0f}});
  auto cost_of = [](const std::vector<KeyRepair>& list, const std::string& keys) {
    for (const auto& k : list) if (k.keys == keys) return k.cost;
    return -1.0f;
  };
  CHECK(cost_of(bieu_right, "biru") > 0 &&
        cost_of(bieu_right, "biru") < cost_of(bieu_static, "biru"));
  CHECK(cost_of(bieu_left, "biwu") > 0 &&
        cost_of(bieu_left, "biwu") < cost_of(bieu_static, "biwu"));
  const float right_biwu = cost_of(bieu_right, "biwu");
  CHECK(right_biwu < 0 || cost_of(bieu_right, "biru") < right_biwu);
  const float left_biru = cost_of(bieu_left, "biru");
  CHECK(left_biru < 0 || cost_of(bieu_left, "biwu") < left_biru);

  // Omission repair for full pinyin.
  CHECK(ContainsRepair(GenerateKeyRepairs("meiweti", Layout::kFullPinyin, lex, no_touch),
                       "meiwenti"));
  // Xiaohe: neighbour in a single bad pair, and odd-length double tap.
  auto rf = GenerateKeyRepairs("vfbuci", Layout::kFlypy, lex, no_touch);
  CHECK(rf.empty());  // Clean.
  CHECK(ContainsRepair(GenerateKeyRepairs("vffbuco", Layout::kFlypy, lex, no_touch), "vfbuco"));
  // "hq" is not a Xiaohe code; q->w (horizontal neighbour) spells "hw" (hei).
  CHECK(ContainsRepair(GenerateKeyRepairs("nihq", Layout::kFlypy, lex, no_touch), "nihw"));

  // Trailing `[bpmdtnl]ain` transposition detection (e.g. `jintain` -> `jintian`).
  std::string ain_fixed;
  CHECK(TrailingAinTransposition("jintain", ain_fixed) && ain_fixed == "jintian");
  CHECK(TrailingAinTransposition("fangbain", ain_fixed) && ain_fixed == "fangbian");
  CHECK(TrailingAinTransposition("yidain", ain_fixed) && ain_fixed == "yidian");
  CHECK(!TrailingAinTransposition("main", ain_fixed));   // Too short / English word.
  CHECK(!TrailingAinTransposition("pain", ain_fixed));   // Too short / English word.
  CHECK(!TrailingAinTransposition("jintian", ain_fixed));

  // Ziranma & Microsoft Double Pinyin layout detection, encoding, and broken-input repair.
  CHECK(LayoutForSchema("songyan_double_pinyin") == Layout::kZiranma);
  CHECK(LayoutForSchema("songyan_mspy") == Layout::kMspy);
  CHECK(CanonicalSyllableToZiranma("zhong") == "vs");
  CHECK(CanonicalSyllableToZiranma("zhuang") == "vd");
  CHECK(CanonicalSyllableToZiranma("hao") == "hk");
  CHECK(CanonicalSyllableToZiranma("qing") == "qy");
  CHECK(CanonicalSyllableToMspy("zhong") == "vs");
  CHECK(CanonicalSyllableToMspy("ai") == "ol");
  CHECK(CanonicalSyllableToMspy("qing") == "q;");
  CHECK(CanonicalSyllableToMspy("nv") == "ny");
  CHECK(CanonicalSyllableToMspy("nve") == "nv");
  CHECK(CanonicalSyllableToDoublePinyinAlt("nve", Layout::kMspy) == "nt");
  CHECK(ClassifyInputParse("q;tm", Layout::kMspy) == InputParseKind::kCleanComplete);
  CHECK(ClassifyInputParse("nihk", Layout::kZiranma) == InputParseKind::kCleanComplete);
  // Build Ziranma/MSPY test lexicons and verify double-tap & neighbour repair.
  RepairLexicon zlex;
  RepairLexicon mlex;
  for (const auto& code : GetStaticPinyinTables().ziranma_codes) zlex.flypy_codes[code] = 8.0f;
  for (const auto& code : GetStaticPinyinTables().mspy_codes) mlex.flypy_codes[code] = 8.0f;
  mlex.flypy_codes[PackKeys("q;")] = 12.0f;
  CHECK(ContainsRepair(GenerateKeyRepairs("vffbuco", Layout::kZiranma, zlex, no_touch), "vfbuco"));
  CHECK(ContainsRepair(GenerateKeyRepairs("q;;tm", Layout::kMspy, mlex, no_touch), "q;tm"));
  CHECK(ContainsRepair(GenerateKeyRepairs("qtm", Layout::kMspy, mlex, no_touch), "q;tm"));

  // Every emitted full-pinyin repair parses, and syl_count matches the static parse.
  const auto& t = GetStaticPinyinTables();
  for (const char* in : {"kuaidkgui", "meiweti", "jintianlushangducehdule", "xainzai"}) {
    for (const auto& k : GenerateKeyRepairs(in, Layout::kFullPinyin, lex, no_touch)) {
      CHECK(StaticFullPinyinMinSyls(k.keys, t.full_syls) == k.syl_count);
    }
  }
}

}  // namespace

int main() {
  TestKeyGeometry();
  TestTouchAdjustedDist();
  TestFlypy();
  TestPackAndParse();
  TestTouchTrace();
  TestRepairGenerator();
  if (g_failures) {
    std::fprintf(stderr, "test_typo: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_typo: PASS\n");
  return 0;
}
