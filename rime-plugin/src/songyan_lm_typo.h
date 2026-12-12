// Pure keyboard-geometry, pinyin-parsing, touch-trace, and typo-repair helpers used by
// songyan_lm_rime.cc. Kept free of librime so the logic can be unit tested standalone
// (rime-plugin/tests/test_typo.cc). Header-only so hosts only copy one more file next to
// songyan_lm_rime.cc.

#ifndef SONGYAN_LM_TYPO_H_
#define SONGYAN_LM_TYPO_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace songyan_lm {

// Split UTF-8 string into byte start offsets of each codepoint (plus trailing s.size()).
inline std::vector<size_t> Utf8CodepointOffsets(const std::string& s) {
  std::vector<size_t> offs;
  offs.reserve(s.size() / 2 + 2);
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  for (size_t i = 0; i < n;) {
    offs.push_back(i);
    unsigned char b0 = p[i];
    size_t clen = 1;
    if ((b0 & 0xE0) == 0xC0) clen = 2;
    else if ((b0 & 0xF0) == 0xE0) clen = 3;
    else if ((b0 & 0xF8) == 0xF0) clen = 4;
    i += (i + clen <= n) ? clen : 1;
  }
  offs.push_back(n);
  return offs;
}

inline size_t CountUtf8Codepoints(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++n;
  }
  return n;
}

// ---------------------------------------------------------------------------------------------
// Keyboard geometry. Staggered mobile QWERTY on an isotropic grid: one unit is one key pitch
// both horizontally (key width) and vertically (row height).

struct KeyCenter {
  float row;
  float col;
};

inline const std::array<KeyCenter, 26>& QwertyKeyCenters() {
  static const std::array<KeyCenter, 26> kCenters = []() {
    std::array<KeyCenter, 26> centers{};
    const char* rows[3] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
    const float x_off[3] = {0.0f, 0.35f, 0.85f};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; rows[r][c] != '\0'; ++c) {
        centers[static_cast<size_t>(rows[r][c] - 'a')] = {static_cast<float>(r),
                                                          static_cast<float>(c) + x_off[r]};
      }
    }
    return centers;
  }();
  return kCenters;
}

inline bool GetQwertyKeyCenter(char ch, float& out_r, float& out_c) {
  if (ch < 'a' || ch > 'z') return false;
  const KeyCenter& k = QwertyKeyCenters()[static_cast<size_t>(ch - 'a')];
  out_r = k.row;
  out_c = k.col;
  return true;
}

struct QwertyNeighbor {
  char key;
  float dist;  // Euclidean key-centre distance in key pitches.
};

// Keys within this distance count as physical neighbours (covers the diagonal row-stagger).
constexpr float kQwertyNeighborMaxDist = 1.25f;

inline const std::vector<QwertyNeighbor>& GetQwertyNeighbors(char ch) {
  static const std::vector<QwertyNeighbor> kEmpty;
  static const std::array<std::vector<QwertyNeighbor>, 26> kTable = []() {
    std::array<std::vector<QwertyNeighbor>, 26> tbl;
    const auto& centers = QwertyKeyCenters();
    for (int a = 0; a < 26; ++a) {
      for (int b = 0; b < 26; ++b) {
        if (a == b) continue;
        const float dr = centers[a].row - centers[b].row;
        const float dc = centers[a].col - centers[b].col;
        const float d = std::hypot(dr, dc);
        if (d <= kQwertyNeighborMaxDist) {
          tbl[static_cast<size_t>(a)].push_back({static_cast<char>('a' + b), d});
        }
      }
      std::sort(tbl[static_cast<size_t>(a)].begin(), tbl[static_cast<size_t>(a)].end(),
                [](const QwertyNeighbor& x, const QwertyNeighbor& y) {
                  return x.dist != y.dist ? x.dist < y.dist : x.key < y.key;
                });
    }
    return tbl;
  }();
  if (ch < 'a' || ch > 'z') return kEmpty;
  return kTable[static_cast<size_t>(ch - 'a')];
}

// Host touch offsets are clamped to this many key pitches from the tapped key centre.
constexpr float kTouchOffsetClamp = 0.75f;

// Noisy-channel cost of reading a tap on `typed` as a mistyped `neighbor`, in squared key
// pitches: |touch - neighbor|^2 - |touch - typed|^2. Under an isotropic Gaussian touch model this
// is 2*sigma^2 * (log p(touch | typed) - log p(touch | neighbor)). With no offset (dx = dy = 0)
// it is base_dist^2, so a horizontal neighbour costs exactly 1.0 with or without touch data.
// dx is right-positive in key widths, dy is down-positive in row heights.
inline float TouchAdjustedNeighborDist(char typed, char neighbor, float base_dist, float dx,
                                       float dy) {
  float r0 = 0.0f, c0 = 0.0f, r1 = 0.0f, c1 = 0.0f;
  if (!GetQwertyKeyCenter(typed, r0, c0) || !GetQwertyKeyCenter(neighbor, r1, c1)) {
    return base_dist * base_dist;
  }
  const float tr = r0 + dy;
  const float tc = c0 + dx;
  const float d_nb_sq = (r1 - tr) * (r1 - tr) + (c1 - tc) * (c1 - tc);
  const float d_self_sq = dx * dx + dy * dy;
  return std::clamp(d_nb_sq - d_self_sq, 0.25f, 2.0f);
}

// ---------------------------------------------------------------------------------------------
// Pinyin syllables.

// Exact Xiaohe Double Pinyin (songyan_flypy) encoder matching songyan_algebra.yaml.
inline std::string CanonicalSyllableToFlypy(const std::string& syl) {
  if (syl.empty()) return {};
  // Zero-initial syllables: a->aa, e->ee, o->oo, ai->ai, ang->ah, eng->eg, etc.
  if (syl == "a" || syl == "e" || syl == "o") return syl + syl;
  if (syl == "ai" || syl == "ei" || syl == "ao" || syl == "ou" || syl == "an" || syl == "en" ||
      syl == "er") {
    return syl;
  }
  if (syl == "ang") return "ah";
  if (syl == "eng") return "eg";

  char init = syl[0];
  size_t fin_pos = 1;
  if (syl.size() >= 2 && syl[1] == 'h') {
    if (syl[0] == 's') { init = 'u'; fin_pos = 2; }
    else if (syl[0] == 'c') { init = 'i'; fin_pos = 2; }
    else if (syl[0] == 'z') { init = 'v'; fin_pos = 2; }
  }
  std::string fin = syl.substr(fin_pos);
  char f = '\0';
  if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
  else if (fin == "iu") f = 'q';
  else if (fin == "ei") f = 'w';
  else if (fin == "uan") f = 'r';
  else if (fin == "ue" || fin == "ve") f = 't';
  else if (fin == "un") f = 'y';
  else if (fin == "uo") f = 'o';
  else if (fin == "ie") f = 'p';
  else if (fin == "ong" || fin == "iong") f = 's';
  else if (fin == "ing" || fin == "uai") f = 'k';
  else if (fin == "ai") f = 'd';
  else if (fin == "en") f = 'f';
  else if (fin == "eng") f = 'g';
  else if (fin == "iang" || fin == "uang") f = 'l';
  else if (fin == "ang") f = 'h';
  else if (fin == "ian") f = 'm';
  else if (fin == "an") f = 'j';
  else if (fin == "ou") f = 'z';
  else if (fin == "ia" || fin == "ua") f = 'x';
  else if (fin == "iao") f = 'n';
  else if (fin == "ao") f = 'c';
  else if (fin == "ui") f = 'v';
  else if (fin == "in") f = 'b';
  if (f == '\0') return {};
  return std::string{init, f};
}

// Exact Ziranma Double Pinyin (songyan_double_pinyin) encoder matching songyan_algebra.yaml.
inline std::string CanonicalSyllableToZiranma(const std::string& syl) {
  if (syl.empty()) return {};
  if (syl == "a" || syl == "e" || syl == "o") return syl + syl;
  if (syl == "ai" || syl == "ei" || syl == "ao" || syl == "ou" || syl == "an" || syl == "en" ||
      syl == "er") {
    return syl;
  }
  if (syl == "ang") return "ah";
  if (syl == "eng") return "eg";

  char init = syl[0];
  size_t fin_pos = 1;
  if (syl.size() >= 2 && syl[1] == 'h') {
    if (syl[0] == 's') { init = 'u'; fin_pos = 2; }
    else if (syl[0] == 'c') { init = 'i'; fin_pos = 2; }
    else if (syl[0] == 'z') { init = 'v'; fin_pos = 2; }
  }
  std::string fin = syl.substr(fin_pos);
  char f = '\0';
  if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u" || fin == "v") f = fin[0];
  else if (fin == "iu") f = 'q';
  else if (fin == "ia" || fin == "ua") f = 'w';
  else if (fin == "uan" || fin == "van") f = 'r';
  else if (fin == "ue" || fin == "ve") f = 't';
  else if (fin == "ing" || fin == "uai") f = 'y';
  else if (fin == "uo") f = 'o';
  else if (fin == "un" || fin == "vn") f = 'p';
  else if (fin == "ong" || fin == "iong") f = 's';
  else if (fin == "iang" || fin == "uang") f = 'd';
  else if (fin == "en") f = 'f';
  else if (fin == "eng") f = 'g';
  else if (fin == "ang") f = 'h';
  else if (fin == "ian") f = 'm';
  else if (fin == "an") f = 'j';
  else if (fin == "iao") f = 'c';
  else if (fin == "ao") f = 'k';
  else if (fin == "ai") f = 'l';
  else if (fin == "ei") f = 'z';
  else if (fin == "ie") f = 'x';
  else if (fin == "ui") f = 'v';
  else if (fin == "ou") f = 'b';
  else if (fin == "in") f = 'n';
  if (f == '\0') return {};
  return std::string{init, f};
}

// Exact Microsoft Double Pinyin (songyan_mspy) encoder matching songyan_algebra.yaml.
inline std::string CanonicalSyllableToMspy(const std::string& syl) {
  if (syl.empty()) return {};
  if (syl == "a") return "oa";
  if (syl == "o") return "oo";
  if (syl == "e") return "oe";
  if (syl == "ai") return "ol";
  if (syl == "ei") return "oz";
  if (syl == "ao") return "ok";
  if (syl == "ou") return "ob";
  if (syl == "an") return "oj";
  if (syl == "en") return "of";
  if (syl == "ang") return "oh";
  if (syl == "eng") return "og";
  if (syl == "er") return "or";

  char init = syl[0];
  size_t fin_pos = 1;
  if (syl.size() >= 2 && syl[1] == 'h') {
    if (syl[0] == 's') { init = 'u'; fin_pos = 2; }
    else if (syl[0] == 'c') { init = 'i'; fin_pos = 2; }
    else if (syl[0] == 'z') { init = 'v'; fin_pos = 2; }
  }
  std::string fin = syl.substr(fin_pos);
  char f = '\0';
  if (fin == "a" || fin == "o" || fin == "e" || fin == "i" || fin == "u") f = fin[0];
  else if (fin == "v" || fin == "uai") f = 'y';
  else if (fin == "iu") f = 'q';
  else if (fin == "ia" || fin == "ua") f = 'w';
  else if (fin == "uan") f = 'r';
  else if (fin == "ue") f = 't';
  else if (fin == "ve" || fin == "ui") f = 'v';
  else if (fin == "uo") f = 'o';
  else if (fin == "un") f = 'p';
  else if (fin == "ong" || fin == "iong") f = 's';
  else if (fin == "iang" || fin == "uang") f = 'd';
  else if (fin == "en") f = 'f';
  else if (fin == "eng") f = 'g';
  else if (fin == "ang") f = 'h';
  else if (fin == "ian") f = 'm';
  else if (fin == "an") f = 'j';
  else if (fin == "iao") f = 'c';
  else if (fin == "ao") f = 'k';
  else if (fin == "ai") f = 'l';
  else if (fin == "ing") f = ';';
  else if (fin == "ei") f = 'z';
  else if (fin == "ie") f = 'x';
  else if (fin == "ou") f = 'b';
  else if (fin == "in") f = 'n';
  if (f == '\0') return {};
  return std::string{init, f};
}

enum class Layout { kOther, kFullPinyin, kFlypy, kZiranma, kMspy };

inline bool IsDoublePinyinLayout(Layout layout) {
  return layout == Layout::kFlypy || layout == Layout::kZiranma || layout == Layout::kMspy;
}

inline bool IsLayoutKeyChar(char ch, Layout layout) {
  return (ch >= 'a' && ch <= 'z') || (layout == Layout::kMspy && ch == ';');
}

inline std::string CanonicalSyllableToDoublePinyin(const std::string& syl, Layout layout) {
  switch (layout) {
    case Layout::kFlypy: return CanonicalSyllableToFlypy(syl);
    case Layout::kZiranma: return CanonicalSyllableToZiranma(syl);
    case Layout::kMspy: return CanonicalSyllableToMspy(syl);
    default: return {};
  }
}

// Secondary derived double-pinyin code for algebra `derive/` rules (e.g. mspy `ve -> t` for nve/lve).
inline std::string CanonicalSyllableToDoublePinyinAlt(const std::string& syl, Layout layout) {
  if (layout == Layout::kMspy && syl.size() == 3 && syl[1] == 'v' && syl[2] == 'e') {
    return std::string{syl[0], 't'};
  }
  return {};
}

// Longest Mandarin syllable in keys ("zhuang", "chuang", "shuang").
constexpr size_t kMaxSyllableKeys = 6;

// Packs 1..6 lowercase keys (plus ';' for mspy `ing`) into a unique non-zero integer so syllable
// lookups on keystroke paths never build substrings. Returns 0 for anything else.
inline uint32_t PackKeys(const char* p, size_t len) {
  if (len == 0 || len > kMaxSyllableKeys) return 0;
  uint32_t v = 0;
  for (size_t i = 0; i < len; ++i) {
    uint32_t code = 0;
    if (p[i] >= 'a' && p[i] <= 'z') {
      code = static_cast<uint32_t>(p[i] - 'a' + 1);
    } else if (p[i] == ';') {
      code = 27u;
    } else {
      return 0;
    }
    v = (v << 5) | code;
  }
  return v;
}

inline uint32_t PackKeys(const std::string& s) { return PackKeys(s.data(), s.size()); }

// Static zero-I/O Mandarin syllable & Double Pinyin lookup tables so strict input
// classification never loads a duplicate 65 MB Rime dictionary on keystroke #1.
struct StaticPinyinTables {
  std::unordered_set<uint32_t> full_syls;
  std::unordered_set<uint32_t> full_prefixes;
  std::unordered_set<uint32_t> flypy_codes;
  std::unordered_set<uint32_t> ziranma_codes;
  std::unordered_set<uint32_t> mspy_codes;

  const std::unordered_set<uint32_t>& DoublePinyinCodes(Layout layout) const {
    switch (layout) {
      case Layout::kZiranma: return ziranma_codes;
      case Layout::kMspy: return mspy_codes;
      default: return flypy_codes;
    }
  }
};

inline const StaticPinyinTables& GetStaticPinyinTables() {
  static const StaticPinyinTables kTables = []() {
    static const char kSyllables[] =
        "a ai an ang ao ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu "
        "ca cai can cang cao ce cen ceng cha chai chan chang chao che chen cheng chi chong chou "
        "chu chua chuai chuan chuang chui chun chuo ci cong cou cu cuan cui cun cuo "
        "da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan dui dun duo "
        "e ei en eng er fa fan fang fei fen feng fiao fo fou fu "
        "ga gai gan gang gao ge gei gen geng gong gou gu gua guai guan guang gui gun guo "
        "ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui hun huo "
        "ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun "
        "ka kai kan kang kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo "
        "la lai lan lang lao le lei leng li lia lian liang liao lie lin ling liu lo long lou lu luan lue lun luo lv lve "
        "ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu "
        "na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nue nun nuo nv nve "
        "o ou pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu "
        "qi qia qian qiang qiao qie qin qing qiong qiu qu quan que qun "
        "ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo "
        "sa sai san sang sao se sen seng sha shai shan shang shao she shei shen sheng shi shou "
        "shu shua shuai shuan shuang shui shun shuo si song sou su suan sui sun suo "
        "ta tai tan tang tao te tei teng ti tian tiao tie ting tong tou tu tuan tui tun tuo "
        "wa wai wan wang wei wen weng wo wu "
        "xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun "
        "ya yan yang yao ye yi yin ying yo yong you yu yuan yue yun "
        "za zai zan zang zao ze zei zen zeng zha zhai zhan zhang zhao zhe zhei zhen zheng zhi "
        "zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo zi zong zou zu zuan zui zun zuo";
    StaticPinyinTables t;
    t.full_syls.reserve(512);
    t.full_prefixes.reserve(512);
    t.flypy_codes.reserve(512);
    t.ziranma_codes.reserve(512);
    t.mspy_codes.reserve(512);
    const char* p = kSyllables;
    while (*p) {
      while (*p == ' ') ++p;
      const char* s = p;
      while (*p && *p != ' ') ++p;
      if (p > s) {
        std::string syl(s, static_cast<size_t>(p - s));
        t.full_syls.insert(PackKeys(syl));
        for (size_t l = 1; l < syl.size(); ++l) {
          t.full_prefixes.insert(PackKeys(syl.data(), l));
        }
        std::string fc = CanonicalSyllableToFlypy(syl);
        if (fc.size() == 2) t.flypy_codes.insert(PackKeys(fc));
        std::string zc = CanonicalSyllableToZiranma(syl);
        if (zc.size() == 2) t.ziranma_codes.insert(PackKeys(zc));
        std::string mc = CanonicalSyllableToMspy(syl);
        if (mc.size() == 2) t.mspy_codes.insert(PackKeys(mc));
        std::string mc_alt = CanonicalSyllableToDoublePinyinAlt(syl, Layout::kMspy);
        if (mc_alt.size() == 2) t.mspy_codes.insert(PackKeys(mc_alt));
      }
    }
    return t;
  }();
  return kTables;
}

// Furthest input position reachable by a clean syllable parse from the start.
inline size_t StaticFullPinyinMaxFwd(const std::string& keys,
                                     const std::unordered_set<uint32_t>& syls) {
  const size_t n = keys.size();
  if (n > 63) return 0;
  bool fwd[64] = {};
  fwd[0] = true;
  size_t max_fwd = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!fwd[i]) continue;
    const size_t lim = std::min(kMaxSyllableKeys, n - i);
    for (size_t l = 1; l <= lim; ++l) {
      const uint32_t code = PackKeys(keys.data() + i, l);
      if (code != 0 && syls.count(code)) {
        fwd[i + l] = true;
        if (i + l > max_fwd) max_fwd = i + l;
      }
    }
  }
  return max_fwd;
}

// Minimum syllable count of a full parse (0 if unparseable).
inline int StaticFullPinyinMinSyls(const char* keys, size_t n,
                                   const std::unordered_set<uint32_t>& syls) {
  if (n == 0 || n > 63) return 0;
  constexpr int kInf = 1000000;
  int dp[64];
  for (size_t i = 0; i <= n; ++i) dp[i] = kInf;
  dp[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    if (dp[i] >= kInf) continue;
    const size_t lim = std::min(kMaxSyllableKeys, n - i);
    for (size_t l = 1; l <= lim; ++l) {
      const uint32_t code = PackKeys(keys + i, l);
      if (code != 0 && dp[i] + 1 < dp[i + l] && syls.count(code)) {
        dp[i + l] = dp[i] + 1;
      }
    }
  }
  return (dp[n] < kInf) ? dp[n] : 0;
}

inline int StaticFullPinyinMinSyls(const std::string& keys,
                                   const std::unordered_set<uint32_t>& syls) {
  return StaticFullPinyinMinSyls(keys.data(), keys.size(), syls);
}

inline Layout LayoutForSchema(const std::string& schema_id) {
  if (schema_id == "songyan_pinyin") return Layout::kFullPinyin;
  if (schema_id == "songyan_flypy") return Layout::kFlypy;
  if (schema_id == "songyan_double_pinyin") return Layout::kZiranma;
  if (schema_id == "songyan_mspy") return Layout::kMspy;
  return Layout::kOther;
}

// Inputs longer than this skip strict classification and typo repair altogether.
constexpr size_t kMaxClassifiedInputKeys = 48;

enum class InputParseKind { kOther, kCleanComplete, kIncompleteTrailing, kBroken };

// Single-pass zero-I/O strict parse classification for Songyan Pinyin & Double Pinyin schemas:
//   - kCleanComplete: cleanly parses into complete syllables/pairs (skip broken repair).
//   - kIncompleteTrailing: cleanly formed up to an unfinished trailing syllable (skip both
//     broken repair and surgical Tier-3 while mid-syllable).
//   - kBroken: fails strict parsing and is not a clean trailing prefix (eligible for repair).
inline InputParseKind ClassifyInputParse(const std::string& input, Layout layout) {
  if (layout == Layout::kOther) return InputParseKind::kOther;
  const size_t n = input.size();
  if (n < 2 || n > kMaxClassifiedInputKeys) return InputParseKind::kOther;
  for (char ch : input) {
    if (!IsLayoutKeyChar(ch, layout)) return InputParseKind::kOther;
  }

  const auto& tbl = GetStaticPinyinTables();
  if (IsDoublePinyinLayout(layout)) {
    const auto& dp_codes = tbl.DoublePinyinCodes(layout);
    for (size_t i = 0; i + 1 < n; i += 2) {
      if (!dp_codes.count(PackKeys(input.data() + i, 2))) return InputParseKind::kBroken;
    }
    return (n % 2) == 0 ? InputParseKind::kCleanComplete : InputParseKind::kIncompleteTrailing;
  }

  const size_t max_fwd = StaticFullPinyinMaxFwd(input, tbl.full_syls);
  if (max_fwd == n) return InputParseKind::kCleanComplete;
  const size_t tail_len = n - max_fwd;
  if (tail_len > 0 && tail_len < kMaxSyllableKeys &&
      tbl.full_prefixes.count(PackKeys(input.data() + max_fwd, tail_len))) {
    return InputParseKind::kIncompleteTrailing;
  }
  return InputParseKind::kBroken;
}

// Detects trailing `[bpmdtnl]ain` transpositions of `-ian` (e.g. `jintain` -> `jintian`,
// `fangbain` -> `fangbian`, `yidain` -> `yidian`) that parse as `<C>ai` + trailing `n`
// (kIncompleteTrailing) and thus bypass broken-input repair. Requires at least 5 keys so short
// single syllables and 4-letter English words (`main`, `pain`) stay untouched.
inline bool TrailingAinTransposition(const std::string& input, std::string& out_repaired) {
  const size_t n = input.size();
  if (n < 5 || n > kMaxClassifiedInputKeys) return false;
  if (input[n - 3] != 'a' || input[n - 2] != 'i' || input[n - 1] != 'n') return false;
  const char c = input[n - 4];
  if (c != 'b' && c != 'p' && c != 'm' && c != 'd' && c != 't' && c != 'n' && c != 'l') {
    return false;
  }
  out_repaired = input;
  out_repaired[n - 3] = 'i';
  out_repaired[n - 2] = 'a';
  return ClassifyInputParse(out_repaired, Layout::kFullPinyin) == InputParseKind::kCleanComplete;
}

// ---------------------------------------------------------------------------------------------
// Touch trace (`songyan_lm.touch` property).

struct TouchSample {
  uint32_t seq;  // Host sequence number (0 when the host omits it).
  uint32_t pos;  // Caret position when the sample arrived, i.e. where its key is inserted.
  char ch;
  float dx;
  float dy;
};

// Samples beyond this input position are ignored; strict classification stops at 48 keys anyway.
constexpr size_t kMaxTouchPositions = 64;

// Parses "<seq>:<ch>:<dx_pct>,<dy_pct>" or "<ch>:<dx_pct>,<dy_pct>"; dx/dy are percentages of
// the key width/height (right/down positive), clamped to +/-kTouchOffsetClamp key pitches.
inline bool ParseTouchProperty(const std::string& val, uint32_t& seq, char& ch, float& dx,
                               float& dy) {
  const size_t c1 = val.find(':');
  if (c1 == std::string::npos) return false;
  const size_t c2 = val.find(':', c1 + 1);
  size_t num_start = 0;
  seq = 0;
  if (c2 != std::string::npos && c2 == c1 + 2) {
    ch = val[c1 + 1];
    num_start = c2 + 1;
    seq = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
  } else if (c1 == 1) {
    ch = val[0];
    num_start = c1 + 1;
  } else {
    return false;
  }
  if (ch < 'a' || ch > 'z') return false;
  const size_t comma = val.find(',', num_start);
  if (comma == std::string::npos) return false;
  char* end1 = nullptr;
  char* end2 = nullptr;
  const long dx_pct = std::strtol(val.c_str() + num_start, &end1, 10);
  const long dy_pct = std::strtol(val.c_str() + comma + 1, &end2, 10);
  if (end1 == val.c_str() + num_start || end2 == val.c_str() + comma + 1) return false;
  dx = std::clamp(static_cast<float>(dx_pct) * 0.01f, -kTouchOffsetClamp, kTouchOffsetClamp);
  dy = std::clamp(static_cast<float>(dy_pct) * 0.01f, -kTouchOffsetClamp, kTouchOffsetClamp);
  return true;
}

// Drops samples whose key position no longer exists (backspace, clear, shorter input).
inline void TrimTouchTrace(std::vector<TouchSample>& trace, size_t input_len) {
  trace.erase(std::remove_if(trace.begin(), trace.end(),
                             [&](const TouchSample& s) { return s.pos >= input_len; }),
              trace.end());
}

// Records a sample for the key about to be inserted at `sample.pos`. Samples at or after that
// position belong to keys that were deleted or are about to shift, so they are dropped.
inline void RecordTouchSample(std::vector<TouchSample>& trace, const TouchSample& sample) {
  if (sample.pos >= kMaxTouchPositions) return;
  TrimTouchTrace(trace, sample.pos);
  trace.push_back(sample);
}

// Offset of the tap that produced input[pos], or false when that key has no matching sample
// (non-keycap key, long-press alternate, hardware key, shifted edit); callers then fall back to
// the static key-centre distance for that position only.
inline bool LookupTouchOffset(const std::vector<TouchSample>& trace, const std::string& input,
                              size_t pos, float& dx, float& dy) {
  if (pos >= input.size()) return false;
  for (auto it = trace.rbegin(); it != trace.rend(); ++it) {
    if (it->pos != pos) continue;
    if (it->ch != input[pos]) return false;
    dx = it->dx;
    dy = it->dy;
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------------------------
// Broken-input key repair generation.

// Edit costs on the same scale as TouchAdjustedNeighborDist (a horizontal neighbour slip = 1.0).
constexpr float kRepairCostDoubleTap = 0.80f;
constexpr float kRepairCostSwap = 1.05f;
constexpr float kRepairCostFlypyDelete = 1.05f;
constexpr float kRepairCostFullDelete = 1.20f;
constexpr float kRepairCostFullInsert = 1.35f;
// Xiaohe omission cost decreases with the inserted code's dictionary log-frequency.
constexpr float kRepairCostFlypyInsertBase = 1.85f;
constexpr float kRepairCostFlypyInsertPerLogFreq = 0.04f;
constexpr float kFlypyDefaultLogFreq = 5.0f;
constexpr float kFlypyMaxLogFreq = 16.0f;
// Full pinyin prefers repairs that parse into fewer syllables (fewer abbreviation fragments).
constexpr float kRepairFullPerSyllableCost = 0.18f;
constexpr size_t kMaxKeyRepairs = 8;
// Edits of the same kind cost the same wherever they land, so without this many candidates tie
// and the cheapest-first cut keeps an arbitrary subset. Prefer edits near the position where the
// parse actually breaks, capped so it never reorders different edit kinds.
constexpr float kRepairPositionBiasPerKey = 0.01f;
constexpr size_t kRepairPositionBiasMaxKeys = 8;

// Distance from key position `p` to the span [lo, hi] that contains the parse breakage.
inline float RepairPositionBias(size_t p, size_t lo, size_t hi) {
  const size_t d = (p < lo) ? (lo - p) : (p > hi ? p - hi : 0);
  return kRepairPositionBiasPerKey * static_cast<float>(std::min(d, kRepairPositionBiasMaxKeys));
}

// Dictionary-derived syllable inventory of the active schema.
struct RepairLexicon {
  // Packed full-pinyin syllables (single letters only for a/e/o).
  std::unordered_set<uint32_t> full_syllables;
  // Packed two-key Xiaohe codes -> estimated log-frequency (negative when unknown).
  std::unordered_map<uint32_t, float> flypy_codes;
};

struct KeyRepair {
  std::string keys;
  float cost;
  int syl_count;
};

// Generates localized 1-edit (neighbour substitution, transposition, deletion, insertion)
// repairs of an input that fails strict parsing, ranked by cost with a balanced quota between
// omission insertions and other edits. Returns nothing for clean input.
inline std::vector<KeyRepair> GenerateKeyRepairs(const std::string& input, Layout layout,
                                                 const RepairLexicon& lex,
                                                 const std::vector<TouchSample>& touch) {
  std::vector<KeyRepair> ranked;
  const bool is_dp = IsDoublePinyinLayout(layout);
  if (layout == Layout::kOther) return ranked;
  const size_t n = input.size();
  if (n < 3 || n > kMaxClassifiedInputKeys) return ranked;
  for (char ch : input) {
    if (!IsLayoutKeyChar(ch, layout)) return ranked;
  }

  const auto& static_tbl = GetStaticPinyinTables();
  auto flypy_valid = [&](const char* p) { return lex.flypy_codes.count(PackKeys(p, 2)) != 0; };
  auto dict_syllable = [&](size_t i, size_t l) {
    return lex.full_syllables.count(PackKeys(input.data() + i, l)) != 0;
  };

  // Static-table reachability of the unedited input: an edit confined to [a, b) can only yield a
  // parseable string if some clean prefix boundary lies within one syllable before a and some
  // clean suffix boundary within one syllable after b, so most edits are rejected in O(1).
  bool sfwd[kMaxClassifiedInputKeys + 1] = {};
  bool sbwd[kMaxClassifiedInputKeys + 1] = {};
  if (!is_dp) {
    sfwd[0] = true;
    for (size_t i = 0; i < n; ++i) {
      if (!sfwd[i]) continue;
      for (size_t l = 1; l <= std::min(kMaxSyllableKeys, n - i); ++l) {
        if (static_tbl.full_syls.count(PackKeys(input.data() + i, l))) sfwd[i + l] = true;
      }
    }
    sbwd[n] = true;
    for (size_t i = n; i-- > 0;) {
      for (size_t l = 1; l <= std::min(kMaxSyllableKeys, n - i); ++l) {
        if (sbwd[i + l] && static_tbl.full_syls.count(PackKeys(input.data() + i, l))) {
          sbwd[i] = true;
          break;
        }
      }
    }
  }
  // Edited string keeps input[0, a) and input[b_in, n); its edited middle ends at b_out.
  auto full_window_parseable = [&](size_t a, size_t b_in, size_t b_out, size_t m) {
    bool left = false;
    for (size_t i = (a >= kMaxSyllableKeys - 1 ? a - (kMaxSyllableKeys - 1) : 0); i <= a; ++i) {
      if (sfwd[i]) { left = true; break; }
    }
    if (!left) return false;
    for (size_t j = b_out; j <= std::min(m, b_out + kMaxSyllableKeys - 1); ++j) {
      if (sbwd[j - b_out + b_in]) return true;
    }
    return false;
  };

  std::unordered_map<std::string, std::pair<float, int>> repair_map;
  std::string buf;
  buf.reserve(n + 1);
  auto add_repair = [&](const std::string& cand, float cost) {
    int sc = 0;
    if (is_dp) {
      if (cand.empty() || (cand.size() % 2) != 0) return;
      for (size_t i = 0; i < cand.size(); i += 2) {
        if (!flypy_valid(cand.data() + i)) return;
      }
      sc = static_cast<int>(cand.size() / 2);
    } else {
      sc = StaticFullPinyinMinSyls(cand, static_tbl.full_syls);
      if (sc <= 0) return;
    }
    auto it = repair_map.find(cand);
    if (it == repair_map.end()) {
      repair_map.emplace(cand, std::make_pair(cost, sc));
    } else if (cost < it->second.first) {
      it->second = {cost, sc};
    }
  };
  auto sub_cost = [&](size_t p, const QwertyNeighbor& nb) {
    float dx = 0.0f, dy = 0.0f;
    LookupTouchOffset(touch, input, p, dx, dy);
    return TouchAdjustedNeighborDist(input[p], nb.key, nb.dist, dx, dy);
  };

  // Key span where the parse breaks; edits further away are mildly penalised.
  size_t focus_lo = 0;
  size_t focus_hi = n > 0 ? n - 1 : 0;
  if (is_dp) {
    for (size_t i = 0; i + 1 < n; i += 2) {
      if (!flypy_valid(input.data() + i)) {
        focus_lo = i;
        focus_hi = i + 1;
        break;
      }
      focus_lo = i + 2;
      focus_hi = n > 0 ? n - 1 : 0;
    }
  }

  if (is_dp) {
    if ((n % 2) == 0) {
      std::vector<size_t> bad;
      for (size_t i = 0; i < n; i += 2) {
        if (!flypy_valid(input.data() + i)) bad.push_back(i);
      }
      if (bad.empty()) return ranked;
      if (bad.size() == 1) {
        const size_t pos = bad[0];
        for (size_t off = 0; off < 2; ++off) {
          const size_t p = pos + off;
          for (const auto& nb : GetQwertyNeighbors(input[p])) {
            buf = input;
            buf[p] = nb.key;
            add_repair(buf, sub_cost(p, nb) + RepairPositionBias(p, focus_lo, focus_hi));
          }
        }
        for (size_t p = (pos > 0 ? pos - 1 : 0); p < std::min(n - 1, pos + 2); ++p) {
          if (input[p] != input[p + 1]) {
            buf = input;
            std::swap(buf[p], buf[p + 1]);
            add_repair(buf, kRepairCostSwap + RepairPositionBias(p, focus_lo, focus_hi));
          }
        }
      } else if (bad.size() == 2 && bad[1] == bad[0] + 2) {
        const size_t mid = bad[0] + 1;
        if (input[mid] != input[mid + 1]) {
          buf = input;
          std::swap(buf[mid], buf[mid + 1]);
          add_repair(buf, kRepairCostSwap);
        }
      }
    } else {
      // Odd length: single deletion (double-tap/graze) or frequency-ranked single insertion.
      bool pref_ok[kMaxClassifiedInputKeys + 2];
      bool suff_ok[kMaxClassifiedInputKeys + 2];
      std::fill(pref_ok, pref_ok + n + 1, true);
      std::fill(suff_ok, suff_ok + n + 1, true);
      for (size_t i = 2; i <= n; i += 2) {
        pref_ok[i] = pref_ok[i - 2] && flypy_valid(input.data() + i - 2);
      }
      for (size_t i = n - 2;; i -= 2) {
        suff_ok[i] = suff_ok[i + 2] && flypy_valid(input.data() + i);
        if (i < 2) break;
      }
      for (size_t p = 0; p < n; ++p) {
        if (!pref_ok[p - (p % 2)]) continue;
        buf.assign(input, 0, p);
        buf.append(input, p + 1, std::string::npos);
        const bool is_dup = (p > 0 && input[p] == input[p - 1]) ||
                            (p + 1 < n && input[p] == input[p + 1]);
        add_repair(buf, (is_dup ? kRepairCostDoubleTap : kRepairCostFlypyDelete) +
                            RepairPositionBias(p, focus_lo, focus_hi));
      }
      auto insert_cost = [&](char a, char b, float& cost) {
        const char code[2] = {a, b};
        auto fit = lex.flypy_codes.find(PackKeys(code, 2));
        if (fit == lex.flypy_codes.end()) return false;
        const float lf =
            fit->second >= 0.0f ? std::min(kFlypyMaxLogFreq, fit->second) : kFlypyDefaultLogFreq;
        cost = kRepairCostFlypyInsertBase - kRepairCostFlypyInsertPerLogFreq * lf;
        return true;
      };
      for (size_t p = 0; p <= n; ++p) {
        const bool even = (p % 2) == 0;
        if (even ? !(p < n && pref_ok[p] && suff_ok[p + 1]) : !(pref_ok[p - 1] && suff_ok[p])) {
          continue;
        }
        auto try_insert = [&](char ch) {
          float cost = 0.0f;
          if (!(even ? insert_cost(ch, input[p], cost) : insert_cost(input[p - 1], ch, cost))) {
            return;
          }
          buf.assign(input, 0, p);
          buf.push_back(ch);
          buf.append(input, p, std::string::npos);
          add_repair(buf, cost + RepairPositionBias(p, focus_lo, focus_hi));
        };
        for (char ch = 'a'; ch <= 'z'; ++ch) try_insert(ch);
        if (layout == Layout::kMspy) try_insert(';');
      }
    }
  } else {
    // Dictionary-syllable reachability (no 1-letter abbreviation fallback).
    bool fwd[kMaxClassifiedInputKeys + 1] = {};
    bool bwd[kMaxClassifiedInputKeys + 1] = {};
    fwd[0] = true;
    for (size_t i = 0; i < n; ++i) {
      if (!fwd[i]) continue;
      for (size_t l = 1; l <= std::min(kMaxSyllableKeys, n - i); ++l) {
        if (dict_syllable(i, l)) fwd[i + l] = true;
      }
    }
    bwd[n] = true;
    for (size_t i = n; i-- > 0;) {
      for (size_t l = 1; l <= std::min(kMaxSyllableKeys, n - i); ++l) {
        if (bwd[i + l] && dict_syllable(i, l)) {
          bwd[i] = true;
          break;
        }
      }
    }
    if (fwd[n]) return ranked;

    size_t max_fwd = 0;
    for (size_t i = n; i > 0; --i) {
      if (fwd[i]) { max_fwd = i; break; }
    }
    size_t min_bwd = n;
    for (size_t i = 0; i < n; ++i) {
      if (bwd[i]) { min_bwd = i; break; }
    }
    // Intentional abbreviation shield: skip strings like "jttqzbc" with mostly unparsed initials.
    if (max_fwd + (n - min_bwd) < n / 2) return ranked;

    const size_t lo_edge = std::min(max_fwd, min_bwd);
    const size_t hi_edge = std::max(max_fwd, min_bwd);
    focus_lo = lo_edge;
    focus_hi = (hi_edge > 0) ? hi_edge - 1 : 0;
    const size_t lo = (lo_edge > 6) ? (lo_edge - 6) : 0;
    const size_t hi = std::min(n, hi_edge + 6);
    for (size_t p = lo; p < hi; ++p) {
      if (full_window_parseable(p, p + 1, p + 1, n)) {
        for (const auto& nb : GetQwertyNeighbors(input[p])) {
          buf = input;
          buf[p] = nb.key;
          add_repair(buf, sub_cost(p, nb) + RepairPositionBias(p, focus_lo, focus_hi));
        }
      }
      if (p + 1 < n && input[p] != input[p + 1] && full_window_parseable(p, p + 2, p + 2, n)) {
        buf = input;
        std::swap(buf[p], buf[p + 1]);
        add_repair(buf, kRepairCostSwap + RepairPositionBias(p, focus_lo, focus_hi));
      }
      if (full_window_parseable(p, p + 1, p, n - 1)) {
        const bool is_dup = (p > 0 && input[p] == input[p - 1]) ||
                            (p + 1 < n && input[p] == input[p + 1]);
        buf.assign(input, 0, p);
        buf.append(input, p + 1, std::string::npos);
        add_repair(buf, (is_dup ? kRepairCostDoubleTap : kRepairCostFullDelete) +
                            RepairPositionBias(p, focus_lo, focus_hi));
      }
    }
    const size_t ins_lo = (lo_edge > 2) ? (lo_edge - 2) : 0;
    const size_t ins_hi = std::min(n, hi_edge + 2);
    for (size_t p = ins_lo; p <= ins_hi; ++p) {
      if (!full_window_parseable(p, p, p + 1, n + 1)) continue;
      for (char ch = 'a'; ch <= 'z'; ++ch) {
        buf.assign(input, 0, p);
        buf.push_back(ch);
        buf.append(input, p, std::string::npos);
        add_repair(buf, kRepairCostFullInsert + RepairPositionBias(p, focus_lo, focus_hi));
      }
    }
  }

  if (repair_map.empty()) return ranked;
  // Keep a balanced top-8 across non-insertion edits and omission insertions so cheaper
  // single-key deletions/substitutions never starve omission repairs (e.g. Xiaohe odd-length
  // omissions or Full Pinyin omitted vowels/consonants like "meiweti" -> "meiwenti").
  std::vector<KeyRepair> non_ins;
  std::vector<KeyRepair> ins_only;
  non_ins.reserve(repair_map.size());
  ins_only.reserve(repair_map.size());
  for (auto& kv : repair_map) {
    KeyRepair kr{kv.first, kv.second.first, kv.second.second};
    if (kr.keys.size() > n) {
      ins_only.push_back(std::move(kr));
    } else {
      non_ins.push_back(std::move(kr));
    }
  }
  auto cmp_repair = [&](const KeyRepair& a, const KeyRepair& b) {
    const float sa =
        a.cost + (is_dp ? 0.0f : kRepairFullPerSyllableCost * static_cast<float>(a.syl_count));
    const float sb =
        b.cost + (is_dp ? 0.0f : kRepairFullPerSyllableCost * static_cast<float>(b.syl_count));
    if (sa != sb) return sa < sb;
    return a.keys < b.keys;
  };
  std::sort(non_ins.begin(), non_ins.end(), cmp_repair);
  std::sort(ins_only.begin(), ins_only.end(), cmp_repair);

  ranked.reserve(kMaxKeyRepairs);
  const size_t ins_quota = is_dp ? 5 : 3;
  const size_t non_ins_take =
      std::min(non_ins.size(), kMaxKeyRepairs - std::min(ins_only.size(), ins_quota));
  for (size_t i = 0; i < non_ins_take; ++i) ranked.push_back(std::move(non_ins[i]));
  const size_t ins_take = std::min(ins_only.size(), kMaxKeyRepairs - ranked.size());
  for (size_t i = 0; i < ins_take; ++i) ranked.push_back(std::move(ins_only[i]));
  for (size_t i = non_ins_take; i < non_ins.size() && ranked.size() < kMaxKeyRepairs; ++i) {
    ranked.push_back(std::move(non_ins[i]));
  }
  return ranked;
}

}  // namespace songyan_lm

#endif  // SONGYAN_LM_TYPO_H_
