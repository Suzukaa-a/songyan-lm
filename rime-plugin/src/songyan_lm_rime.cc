// Thin librime plugin bridging SongyanLM (.sylm) into Songyan iOS & Android.
//
// Invariants enforced:
//   1. Process-wide singleton model + session owned strictly by the Rime engine serial thread.
//   2. Fail-closed: unloaded, disabled (password / no-personalized-learning), or coalesced
//      (pending_keys > 0) immediately passes through upstream Rime candidates untouched.
//   3. Preserves original rime::an<rime::Candidate> pointers so UserDictionary learning and
//      .userdb.txt backup/merge stay 100% intact.
//   4. Span grouping: reranks ONLY within candidates covering the exact same [start, end)
//      input span, never mixing full sentences with single-character fallbacks.

#include "songyan_lm_rime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <rime/candidate.h>
#include <rime/component.h>
#include <rime/config.h>
#include <rime/context.h>
#include <rime/deployer.h>
#include <rime/dict/dictionary.h>
#include <rime/engine.h>
#include <rime/filter.h>
#include <rime/gear/grammar.h>
#include <rime/gear/translator_commons.h>
#include <rime/key_event.h>
#include <rime/processor.h>
#include <rime/registry.h>
#include <rime/schema.h>
#include <rime/segmentation.h>
#include <rime/service.h>
#include <rime/translation.h>
#include <rime/translator.h>
#include <rime_api.h>
#include <filesystem>
#include <memory>
#ifdef RB_WITH_GRAMMAR
#include <octagram.h>
#endif

namespace {

constexpr size_t kMaxRerankCandidates = 16;
constexpr int kPredictBeamWidth = 6;
constexpr int kPredictMaxSteps = 2;
constexpr int kPredictMaxCandidates = 24;
// Context window hysteresis: let context grow to ~120 CJK chars (360B) before trimming back
// to ~64 CJK chars (192B), preventing full KV-cache thrashing on every commit in long chats.
constexpr size_t kMaxContextBytes = 360;
constexpr size_t kTrimContextBytes = 192;
// Only neurally rerank secondary shorter-span groups if they have >=2 chars and start within
// the top visible candidate positions; trailing single-char fallbacks stay in Rime+.sygr order.
constexpr size_t kMaxSecondaryRerankStartRank = 6;
// Gentle prior preserving Rime/UserDictionary top-rank preference when LM scores are tied.
constexpr float kRimeRankPriorWeight = 0.15f;
// Downweight Rime's cumulative multi-segment Sentence weight relative to SongyanLM so
// max_sentences alternatives can be promoted without double-counting edge/grammar penalties.
constexpr float kSentenceRimePriorWeight = 0.25f;
// Empirically calibrated (eval_synergy.py across 18M/30M .sylm x 2M/6M .sygr): when .sygr is
// active with non-empty host context, scaling phrase relative weight to 0.30 avoids double-counting
// .sygr while preserving .sygr's +2.36% slang/entity precision edge.
constexpr float kPhraseWithGrammarPriorWeight = 0.30f;
// Clamp relative Rime/grammar weight drop so an OOV cliff cannot override neural LM semantics.
constexpr float kMinRelativeRimeWeight = -10.0f;
// Gentle protection for UserDictionary-learned phrases (custom names / workplace jargon) so a
// compact 18M/30M model does not demote explicitly learned user vocabulary.
constexpr float kUserPhraseProtectionBonus = 1.0f;
// Stronger protection for dynamically updated hotword dictionary entries (e.g. brand-new internet
// slang pushed via songyan-pinyin without retraining .sylm).
constexpr float kHotwordProtectionBonus = 3.0f;
// Temporary penalty when the user commits a candidate and immediately backspaces it away.
constexpr float kRejectedCandidatePenalty = 4.0f;
// In-memory session recency personalization cap (never persisted; wiped on privacy disable).
constexpr size_t kMaxSessionPhraseEntries = 128;
constexpr float kSessionRecencyStepBonus = 0.5f;
constexpr float kSessionRecencyMaxBonus = 1.5f;
// Natural-log weight gap separating exact matches from heavily penalized typo corrections
// (librime kCorrectionCredibility = log(0.01) ≈ -4.605). Applied to non-sentence phrases only.
constexpr double kCorrectionWeightGap = 3.5;

// Split UTF-8 string into byte start offsets of each codepoint (plus trailing s.size()).
std::vector<size_t> Utf8CodepointOffsets(const std::string& s) {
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

// Staggered mobile QWERTY key centers for 1-edit physical neighbor distance calculation.
struct QwertyNeighbor {
  char key;
  float dist;
};

bool GetQwertyKeyCenter(char ch, float& out_r, float& out_c) {
  static const std::unordered_map<char, std::pair<float, float>> kPos = []() {
    std::unordered_map<char, std::pair<float, float>> pos;
    const char* rows[3] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
    const float x_off[3] = {0.0f, 0.35f, 0.85f};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; rows[r][c] != '\0'; ++c) {
        pos[rows[r][c]] = {static_cast<float>(r), static_cast<float>(c) + x_off[r]};
      }
    }
    return pos;
  }();
  auto it = kPos.find(ch);
  if (it == kPos.end()) return false;
  out_r = it->second.first;
  out_c = it->second.second;
  return true;
}

// 2D isotropic Gaussian log-likelihood ratio between a neighbor key and the tapped key given the
// normalized signed touch offset (dx right, dy down, in key-width/height units).
// When (dx, dy) == (0, 0), returns base_dist^2 (1.0 for horizontal neighbors, matching static cost).
float TouchAdjustedNeighborDist(char typed, char neighbor, float base_dist, float dx, float dy) {
  if (dx == 0.0f && dy == 0.0f) return base_dist;
  float r0 = 0.0f, c0 = 0.0f, r1 = 0.0f, c1 = 0.0f;
  if (!GetQwertyKeyCenter(typed, r0, c0) || !GetQwertyKeyCenter(neighbor, r1, c1)) {
    return base_dist;
  }
  const float tr = r0 + dy;
  const float tc = c0 + dx;
  const float d_nb_sq = (r1 - tr) * (r1 - tr) + (c1 - tc) * (c1 - tc);
  const float d_self_sq = dx * dx + dy * dy;
  return std::clamp(d_nb_sq - d_self_sq, 0.25f, 2.0f);
}

const std::vector<QwertyNeighbor>& GetQwertyNeighbors(char ch) {
  static const std::vector<QwertyNeighbor> kEmpty;
  static const std::unordered_map<char, std::vector<QwertyNeighbor>> kTable = []() {
    std::unordered_map<char, std::pair<float, float>> pos;
    const char* rows[3] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
    const float x_off[3] = {0.0f, 0.35f, 0.85f};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; rows[r][c] != '\0'; ++c) {
        pos[rows[r][c]] = {static_cast<float>(r), static_cast<float>(c) + x_off[r]};
      }
    }
    std::unordered_map<char, std::vector<QwertyNeighbor>> tbl;
    for (const auto& kv1 : pos) {
      std::vector<QwertyNeighbor> list;
      for (const auto& kv2 : pos) {
        if (kv1.first == kv2.first) continue;
        float dr = kv1.second.first - kv2.second.first;
        float dc = kv1.second.second - kv2.second.second;
        float d = std::hypot(dr, dc);
        if (d <= 1.25f) list.push_back({kv2.first, d});
      }
      std::sort(list.begin(), list.end(),
                [](const QwertyNeighbor& a, const QwertyNeighbor& b) { return a.dist < b.dist; });
      tbl.emplace(kv1.first, std::move(list));
    }
    return tbl;
  }();
  auto it = kTable.find(ch);
  return (it != kTable.end()) ? it->second : kEmpty;
}

// Exact Xiaohe Double Pinyin (songyan_flypy) encoder matching songyan_algebra.yaml.
std::string CanonicalSyllableToFlypy(const std::string& syl) {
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

// Static zero-I/O Mandarin syllable & Xiaohe Double Pinyin lookup tables so strict input
// classification never loads a duplicate 65 MB Rime dictionary on keystroke #1.
struct StaticPinyinTables {
  std::unordered_set<std::string> full_syls;
  std::unordered_set<std::string> full_prefixes;
  std::unordered_set<std::string> flypy_codes;
};

const StaticPinyinTables& GetStaticPinyinTables() {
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
    const char* p = kSyllables;
    while (*p) {
      while (*p == ' ') ++p;
      const char* s = p;
      while (*p && *p != ' ') ++p;
      if (p > s) {
        std::string syl(s, static_cast<size_t>(p - s));
        t.full_syls.insert(syl);
        for (size_t l = 1; l < syl.size(); ++l) {
          t.full_prefixes.insert(syl.substr(0, l));
        }
        std::string fc = CanonicalSyllableToFlypy(syl);
        if (fc.size() == 2) t.flypy_codes.insert(std::move(fc));
      }
    }
    return t;
  }();
  return kTables;
}

// Stack-allocated zero-heap forward reachability check over static Mandarin syllables.
size_t StaticFullPinyinMaxFwd(const std::string& keys, const std::unordered_set<std::string>& syls) {
  const size_t n = keys.size();
  if (n > 63) return 0;
  bool fwd[64] = {};
  fwd[0] = true;
  size_t max_fwd = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!fwd[i]) continue;
    const size_t lim = std::min<size_t>(6, n - i);
    for (size_t l = 1; l <= lim; ++l) {
      if (syls.find(keys.substr(i, l)) != syls.end()) {
        fwd[i + l] = true;
        if (i + l > max_fwd) max_fwd = i + l;
      }
    }
  }
  return max_fwd;
}

// Stack-allocated zero-heap minimum syllable count (returns 0 if unparseable).
int StaticFullPinyinMinSyls(const std::string& keys, const std::unordered_set<std::string>& syls) {
  const size_t n = keys.size();
  if (n == 0 || n > 63) return 0;
  constexpr int kInf = 1000000;
  int dp[64];
  for (size_t i = 0; i <= n; ++i) dp[i] = kInf;
  dp[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    if (dp[i] >= kInf) continue;
    const size_t lim = std::min<size_t>(6, n - i);
    for (size_t l = 1; l <= lim; ++l) {
      if (syls.find(keys.substr(i, l)) != syls.end() && dp[i] + 1 < dp[i + l]) {
        dp[i + l] = dp[i] + 1;
      }
    }
  }
  return (dp[n] < kInf) ? dp[n] : 0;
}

struct GlobalLmState {
  sylm_model_t* model = nullptr;
  sylm_session_t* session = nullptr;
  SygrModel* grammar = nullptr;
#ifdef RB_WITH_GRAMMAR
  std::unique_ptr<rime::OctagramComponent> octagram_factory;
#endif
  std::atomic<bool> enabled{true};
  std::atomic<bool> prediction_enabled{true};
  // -1 = defer to schema YAML (default false), 0 = force off, 1 = force on.
  std::atomic<int> tier3_mode{-1};
  // -1 = defer to schema YAML (default false/sync), 0 = sync with margin gate, 1 = on-demand.
  std::atomic<int> tier3_on_demand_mode{-1};
  std::atomic<bool> tier3_trigger_armed{false};
  std::atomic<int> pending_keys{0};
  std::atomic<bool> last_key_was_backspace{false};
  std::chrono::steady_clock::time_point last_backspace_time{};
  uint32_t consecutive_backspaces = 0;
  // Backspace-aware session suppression: tracks the most recent commit so immediately deleting it
  // suppresses that rejected candidate on the next retype.
  std::string last_committed_text;
  size_t last_committed_chars = 0;
  std::chrono::steady_clock::time_point last_commit_time{};
  size_t deleted_committed_chars = 0;
  std::string suppressed_candidate;
  std::chrono::steady_clock::time_point suppressed_until{};
  // In-memory session recency map (2-6 char phrases); never persisted, cleared on privacy disable.
  std::unordered_map<std::string, uint16_t> session_phrase_counts;
  // Per-composition normalized touch offsets (dx right, dy down) sent via `songyan_lm.touch`
  // property; aligned with cur_input and cleared on commit/reset (zero ABI change, fail-closed).
  struct TouchSample {
    char ch;
    float dx;
    float dy;
  };
  std::vector<TouchSample> touch_trace;
  // Deduplicates `songyan_lm.touch` across SongyanLmFilter and SongyanLmPredictor listeners.
  std::string last_touch_prop_val;
  std::string context_utf8;
  std::vector<std::string> last_predictions;
  // Pointer to the CommitRecord already appended during the current commit_notifier dispatch,
  // preventing double-append when both SongyanLmFilter and SongyanLmPredictor are connected.
  const void* last_commit_record = nullptr;
};

GlobalLmState& state() {
  static GlobalLmState s;
  return s;
}

void TrimUtf8Prefix(std::string& s, size_t max_bytes) {
  if (s.size() <= max_bytes) return;
  size_t cut = s.size() - max_bytes;
  // Advance past UTF-8 continuation bytes so we never split a code point.
  while (cut < s.size() && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) {
    ++cut;
  }
  s.erase(0, cut);
}

bool ParseBoolProperty(const std::string& val, bool default_val) {
  if (val == "0" || val == "false" || val == "False" || val == "FALSE" ||
      val == "off" || val == "no") {
    return false;
  }
  if (val == "1" || val == "true" || val == "True" || val == "TRUE" ||
      val == "on" || val == "yes") {
    return true;
  }
  return default_val;
}

// Standard Rime property channel so any desktop/mobile Rime frontend can pass exact
// text-before-cursor and privacy/prediction flags via `RimeSetProperty` without linking
// against songyan_lm_rime.h.
void ApplyContextProperty(rime::Context* ctx, const std::string& prop,
                          bool allow_tier3_refresh = false) {
  if (!ctx) return;
  if (prop == "songyan_lm.context") {
    const std::string val = ctx->get_property(prop);
    sylm_rime_set_context(val.data(), val.size());
  } else if (prop == "songyan_lm.enabled") {
    const bool en = ParseBoolProperty(ctx->get_property(prop), true);
    sylm_rime_set_enabled(en ? 1 : 0);
    if (!en) {
      sylm_rime_trim_memory();
    }
  } else if (prop == "songyan_lm.prediction") {
    const bool pred = ParseBoolProperty(ctx->get_property(prop), true);
    sylm_rime_set_prediction_enabled(pred ? 1 : 0);
  } else if (prop == "songyan_lm.tier3") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || val == "auto" || val == "default") {
      sylm_rime_set_tier3_enabled(-1);
    } else {
      const bool t3 = ParseBoolProperty(val, false);
      sylm_rime_set_tier3_enabled(t3 ? 1 : 0);
    }
  } else if (prop == "songyan_lm.tier3_on_demand") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || val == "auto" || val == "default") {
      sylm_rime_set_tier3_on_demand(-1);
    } else {
      const bool od = ParseBoolProperty(val, false);
      sylm_rime_set_tier3_on_demand(od ? 1 : 0);
    }
  } else if (prop == "songyan_lm.touch") {
    auto& st = state();
    const std::string val = ctx->get_property(prop);
    if (val.empty()) {
      st.touch_trace.clear();
      st.last_touch_prop_val.clear();
      return;
    }
    if (!st.enabled.load(std::memory_order_acquire)) {
      st.touch_trace.clear();
      return;
    }
    // Both SongyanLmFilter and SongyanLmPredictor subscribe to property_update_notifier; ignore
    // the duplicate dispatch for the exact same `<seq>:<ch>:<dx>,<dy>` value.
    if (val == st.last_touch_prop_val) return;
    st.last_touch_prop_val = val;

    // Auto-heal stale traces after field switches, ctx->Clear(), Escape, raw commits, or
    // skipped backspace passes when pending_keys > 0.
    if (ctx->input().size() < st.touch_trace.size()) {
      st.touch_trace.resize(ctx->input().size());
    }
    // Format: "<seq>:<ch>:<dx_pct>,<dy_pct>" or "<ch>:<dx_pct>,<dy_pct>" (dx/dy in [-75, 75]).
    size_t c1 = val.find(':');
    if (c1 == std::string::npos) return;
    size_t c2 = val.find(':', c1 + 1);
    char ch = '\0';
    size_t num_start = 0;
    if (c2 != std::string::npos && c2 == c1 + 2) {
      ch = val[c1 + 1];
      num_start = c2 + 1;
    } else if (c1 == 1) {
      ch = val[0];
      num_start = c1 + 1;
    } else {
      return;
    }
    if (ch < 'a' || ch > 'z') return;
    size_t comma = val.find(',', num_start);
    if (comma == std::string::npos) return;
    char* end1 = nullptr;
    char* end2 = nullptr;
    long dx_pct = std::strtol(val.c_str() + num_start, &end1, 10);
    long dy_pct = std::strtol(val.c_str() + comma + 1, &end2, 10);
    if (end1 == val.c_str() + num_start || end2 == val.c_str() + comma + 1) return;
    float dx = std::clamp(static_cast<float>(dx_pct) * 0.01f, -0.75f, 0.75f);
    float dy = std::clamp(static_cast<float>(dy_pct) * 0.01f, -0.75f, 0.75f);
    if (st.touch_trace.size() >= 48) st.touch_trace.clear();
    st.touch_trace.push_back({ch, dx, dy});
  } else if (prop == "songyan_lm.tier3_trigger") {
    const std::string val = ctx->get_property(prop);
    if (val.empty() || !ParseBoolProperty(val, true)) {
      state().tier3_trigger_armed.store(false, std::memory_order_release);
    } else if (allow_tier3_refresh) {
      // Accept any truthy or monotonically increasing nonce token (e.g. "1", "2", ...),
      // arm one-shot Tier-3, and ask librime to rebuild the non-confirmed menu synchronously.
      sylm_rime_trigger_tier3_once();
      if (state().tier3_trigger_armed.load(std::memory_order_acquire) && ctx->IsComposing()) {
        ctx->RefreshNonConfirmedComposition();
      }
    }
  }
}

void SyncInitialProperties(rime::Context* ctx) {
  if (!ctx) return;
  const auto& props = ctx->properties();
  if (props.count("songyan_lm.enabled")) ApplyContextProperty(ctx, "songyan_lm.enabled");
  if (props.count("songyan_lm.prediction")) ApplyContextProperty(ctx, "songyan_lm.prediction");
  if (props.count("songyan_lm.tier3")) ApplyContextProperty(ctx, "songyan_lm.tier3");
  if (props.count("songyan_lm.tier3_on_demand")) {
    ApplyContextProperty(ctx, "songyan_lm.tier3_on_demand");
  }
  if (props.count("songyan_lm.tier3_trigger")) {
    ApplyContextProperty(ctx, "songyan_lm.tier3_trigger");
  }
  if (props.count("songyan_lm.context")) ApplyContextProperty(ctx, "songyan_lm.context");
}

// Appends a newly committed record from librime's commit_notifier() exactly once per commit.
// Never called speculatively during typing, so stale commits from an earlier input box cannot
// leak after the host frontend pushes empty cursor context via sylm_rime_set_context("").
size_t CountUtf8Codepoints(const std::string& s) {
  size_t n = 0;
  for (unsigned char c : s) {
    if ((c & 0xC0) != 0x80) ++n;
  }
  return n;
}

void ResetBackspaceStreak(GlobalLmState& st) {
  st.last_key_was_backspace.store(false, std::memory_order_release);
  st.consecutive_backspaces = 0;
}

void ClearSessionPersonalization(GlobalLmState& st) {
  st.last_committed_text.clear();
  st.last_committed_chars = 0;
  st.deleted_committed_chars = 0;
  st.suppressed_candidate.clear();
  st.suppressed_until = {};
  st.session_phrase_counts.clear();
  st.touch_trace.clear();
  st.last_touch_prop_val.clear();
}

bool GetAlignedTouchOffset(const std::string& cur_input, size_t pos, float& dx, float& dy) {
  const auto& trace = state().touch_trace;
  if (trace.size() != cur_input.size() || pos >= cur_input.size()) return false;
  if (trace[pos].ch != cur_input[pos]) return false;
  dx = trace[pos].dx;
  dy = trace[pos].dy;
  return true;
}

void OnCommitFromNotifier(rime::Context* ctx) {
  if (!ctx) return;
  auto& st = state();
  ResetBackspaceStreak(st);
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return;
  const auto& history = ctx->commit_history();
  if (history.empty()) return;
  const auto& last = history.back();
  const void* rec_ptr = static_cast<const void*>(&last);
  if (rec_ptr == st.last_commit_record) {
    return;
  }
  st.last_commit_record = rec_ptr;
  st.touch_trace.clear();
  if (last.text.empty() || last.type == "raw" || last.type == "thru") {
    return;
  }
  const size_t committed_chars = CountUtf8Codepoints(last.text);
  st.last_committed_text = last.text;
  st.last_committed_chars = committed_chars;
  st.last_commit_time = std::chrono::steady_clock::now();
  st.deleted_committed_chars = 0;
  if (!st.suppressed_candidate.empty() && last.text != st.suppressed_candidate) {
    st.suppressed_candidate.clear();
    st.suppressed_until = {};
  }
  if (last.type != "punct" && committed_chars >= 2 && committed_chars <= 6) {
    auto it = st.session_phrase_counts.find(last.text);
    if (it != st.session_phrase_counts.end()) {
      if (it->second < 1000) ++it->second;
    } else if (st.session_phrase_counts.size() < kMaxSessionPhraseEntries) {
      st.session_phrase_counts.emplace(last.text, 1);
    }
  }
  st.context_utf8.append(last.text);
  if (st.context_utf8.size() > kMaxContextBytes) {
    TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
  }
  sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

bool IsAuxCandidateType(const std::string& type) {
  return type == "completion" || type == "raw" || type == "punct" ||
         type == "echo" || type == "prediction";
}

bool IsAsciiEnglishWord(const std::string& s) {
  if (s.empty()) return false;
  bool has_alpha = false;
  for (unsigned char c : s) {
    if (c >= 0x80) return false;
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) has_alpha = true;
  }
  return has_alpha;
}

// Returns true when an exact full-span English dictionary match (table_translator@songyan_en)
// is already present near the top of the candidate pool, so broken-pinyin typo repair does not
// hijack valid English words like "apple", "chrome", "code", "token", or "hello" into Chinese.
bool HasTopExactEnglishMatch(const std::vector<rime::an<rime::Candidate>>& pool, size_t input_len) {
  const size_t check_n = std::min<size_t>(pool.size(), 4);
  for (size_t i = 0; i < check_n; ++i) {
    const auto& c = pool[i];
    if (!c || c->start() != 0 || c->end() != input_len) continue;
    auto genuine = rime::Candidate::GetGenuineCandidate(c);
    const std::string& ctype = genuine ? genuine->type() : c->type();
    if (ctype == "table" && IsAsciiEnglishWord(c->text())) {
      return true;
    }
  }
  return false;
}

// Allows any desktop/mobile Rime frontend (Squirrel, Weasel, fcitx5-rime, ibus-rime, Trime,
// Hamster, Songyan) to load a .sylm model purely from schema YAML (`songyan_lm/model: xxx.sylm`)
// without requiring host-app C API calls. Host apps may still call sylm_rime_load_model() directly.
void MaybeAutoLoadFromSchema(const rime::Ticket& ticket) {
  if (state().session != nullptr || !ticket.schema || !ticket.schema->config()) return;
  std::string model_spec;
  if (!ticket.schema->config()->GetString("songyan_lm/model", &model_spec) || model_spec.empty()) {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path p(model_spec);
  if (p.is_absolute() && fs::is_regular_file(p, ec)) {
    sylm_rime_load_model(p.string().c_str());
    return;
  }
  auto& deployer = rime::Service::instance().deployer();
  fs::path user_candidate = deployer.user_data_dir / p;
  if (fs::is_regular_file(user_candidate, ec)) {
    sylm_rime_load_model(user_candidate.string().c_str());
    return;
  }
  fs::path shared_candidate = deployer.shared_data_dir / p;
  if (fs::is_regular_file(shared_candidate, ec)) {
    sylm_rime_load_model(shared_candidate.string().c_str());
  }
}

class RerankedTranslation : public rime::Translation {
 public:
  RerankedTranslation(std::vector<rime::an<rime::Candidate>> head,
                      rime::an<rime::Translation> tail)
      : head_(std::move(head)), tail_(std::move(tail)) {
    AdvanceIfNeeded();
  }

  bool Next() override {
    if (exhausted()) return false;
    if (idx_ < head_.size()) {
      ++idx_;
      AdvanceIfNeeded();
      return !exhausted();
    }
    if (tail_ && tail_->Next()) {
      return true;
    }
    set_exhausted(true);
    return false;
  }

  rime::an<rime::Candidate> Peek() override {
    if (exhausted()) return nullptr;
    if (idx_ < head_.size()) return head_[idx_];
    return tail_ ? tail_->Peek() : nullptr;
  }

 private:
  void AdvanceIfNeeded() {
    if (idx_ >= head_.size()) {
      if (!tail_ || tail_->exhausted()) {
        set_exhausted(true);
      }
    }
  }

  std::vector<rime::an<rime::Candidate>> head_;
  rime::an<rime::Translation> tail_;
  size_t idx_ = 0;
};

class SongyanLmFilter : public rime::Filter {
 public:
  explicit SongyanLmFilter(const rime::Ticket& ticket) : rime::Filter(ticket) {
    MaybeAutoLoadFromSchema(ticket);
    if (ticket.schema && ticket.schema->config()) {
      auto* cfg = ticket.schema->config();
      bool t3 = false;
      if (cfg->GetBool("songyan_lm/tier3", &t3)) {
        schema_tier3_enabled_ = t3;
      }
      bool t3_od = false;
      if (cfg->GetBool("songyan_lm/tier3_on_demand", &t3_od)) {
        schema_tier3_on_demand_ = t3_od;
      }
      bool t3_surg = true;
      if (cfg->GetBool("songyan_lm/tier3_surgical", &t3_surg)) {
        tier3_surgical_ = t3_surg;
      }
      bool t3_nbr = true;
      if (cfg->GetBool("songyan_lm/tier3_neighbor_patch", &t3_nbr)) {
        tier3_neighbor_patch_ = t3_nbr;
      }
      bool typo_rep = true;
      if (cfg->GetBool("songyan_lm/typo_repair", &typo_rep)) {
        typo_repair_enabled_ = typo_rep;
      }
      int bw = 4;
      if (cfg->GetInt("songyan_lm/tier3_beam_width", &bw)) {
        tier3_beam_width_ = std::clamp(bw, 1, 8);
      }
      int tk = 4;
      if (cfg->GetInt("songyan_lm/tier3_top_k", &tk)) {
        tier3_top_k_ = std::clamp(tk, 1, tier3_beam_width_);
      } else {
        tier3_top_k_ = std::min(tier3_top_k_, tier3_beam_width_);
      }
      int min_s = tier3_surgical_ ? 2 : 4;
      if (cfg->GetInt("songyan_lm/tier3_min_syllables", &min_s)) {
        tier3_min_syllables_ = std::clamp(min_s, 2, 16);
      } else {
        tier3_min_syllables_ = min_s;
      }
      int max_s = 32;
      if (cfg->GetInt("songyan_lm/tier3_max_syllables", &max_s)) {
        tier3_max_syllables_ = std::clamp(max_s, 4, 48);
      }
      double po = 0.0;
      if (cfg->GetDouble("songyan_lm/tier3_prior_offset", &po) && std::isfinite(po)) {
        tier3_prior_offset_ = std::clamp(po, -10.0, 2.0);
      }
      double sm = 2.5;
      if (cfg->GetDouble("songyan_lm/tier3_sync_margin", &sm) && std::isfinite(sm)) {
        tier3_sync_margin_ = std::clamp(sm, 0.0, 20.0);
      }
      double min_avg = -3.2;
      if (cfg->GetDouble("songyan_lm/tier3_sync_min_avg_lm", &min_avg) && std::isfinite(min_avg)) {
        tier3_sync_min_avg_lm_ = std::clamp(min_avg, -15.0, 0.0);
      }
      double spike_th = -7.5;
      if (cfg->GetDouble("songyan_lm/tier3_patch_spike_thresh", &spike_th) &&
          std::isfinite(spike_th)) {
        tier3_patch_spike_thresh_ = static_cast<float>(std::clamp(spike_th, -15.0, -3.0));
      }
      double homo_m = 3.5;
      if (cfg->GetDouble("songyan_lm/tier3_homophone_margin", &homo_m) && std::isfinite(homo_m)) {
        tier3_homophone_margin_ = static_cast<float>(std::clamp(homo_m, 0.0, 10.0));
      }
      double typo_m = 3.0;
      if (cfg->GetDouble("songyan_lm/tier3_typo_margin", &typo_m) && std::isfinite(typo_m)) {
        tier3_typo_margin_ = static_cast<float>(std::clamp(typo_m, 0.5, 12.0));
      }
      double skip_m = 10.0;
      if (cfg->GetDouble("songyan_lm/sygr_skip_margin", &skip_m) && std::isfinite(skip_m)) {
        sygr_skip_margin_ = static_cast<float>(std::clamp(skip_m, 0.0, 30.0));
      }
    }
    if (ticket.schema) {
      schema_id_ = ticket.schema->schema_id();
    }
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      commit_conn_ = ctx->commit_notifier().connect([this](rime::Context* c) {
        prev_input_.clear();
        shrink_streak_ = 0;
        last_tier3_input_.clear();
        last_repair_input_.clear();
        last_repair_texts_.clear();
        OnCommitFromNotifier(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop, /*allow_tier3_refresh=*/true);
          });
    }
  }

  ~SongyanLmFilter() override {
    commit_conn_.disconnect();
    prop_conn_.disconnect();
  }

  rime::an<rime::Translation> Apply(rime::an<rime::Translation> translation,
                                    rime::CandidateList* /*candidates*/) override {
    auto& st = state();
    if (!translation || !st.session ||
        !st.enabled.load(std::memory_order_acquire) ||
        st.pending_keys.load(std::memory_order_acquire) > 0) {
      return translation;
    }
    st.last_commit_record = nullptr;

    const std::string cur_input =
        (engine_ && engine_->context()) ? engine_->context()->input() : std::string();
    // Keep touch_trace trimmed on backspace/clear even when SongyanLmPredictor is not in schema.
    if (cur_input.size() < st.touch_trace.size()) {
      st.touch_trace.resize(cur_input.size());
    }
    const bool input_shrank =
        !prev_input_.empty() && cur_input.size() < prev_input_.size() &&
        prev_input_.compare(0, cur_input.size(), cur_input) == 0;
    if (cur_input.size() > prev_input_.size()) {
      ResetBackspaceStreak(st);
      shrink_streak_ = 0;
    } else if (input_shrank) {
      const auto now = std::chrono::steady_clock::now();
      const bool rapid =
          shrink_streak_ > 0 &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - last_shrink_time_)
                  .count() <= 220;
      shrink_streak_ = rapid ? (shrink_streak_ + 1) : 1;
      last_shrink_time_ = now;
    }
    prev_input_ = cur_input;
    const bool is_deleting =
        input_shrank || st.last_key_was_backspace.load(std::memory_order_acquire);
    // On rapid/held backspace (2+ deletes within 220 ms), skip all neural work so deletion
    // stays sub-millisecond on Rime + .sygr even when each tick finishes faster than repeat rate.
    if (is_deleting && (st.consecutive_backspaces >= 2 || shrink_streak_ >= 2)) {
      return translation;
    }

    const InputParseKind parse_kind =
        cur_input.empty() ? InputParseKind::kOther : ClassifyInputParse(cur_input);
    const bool can_broken_repair =
        typo_repair_enabled_ && !is_deleting && parse_kind == InputParseKind::kBroken &&
        cur_input.size() >= 3;
    // Allow broken-input repair to rescue empty translations (e.g. first-syllable Xiaohe typo
    // like "iwdmqi" for "isdmqi" where Rime produces 0 candidates).
    if (translation->exhausted() && !can_broken_repair) {
      return translation;
    }

    // Pull top-K candidates while keeping original rime::an<Candidate> pointers intact.
    std::vector<rime::an<rime::Candidate>> pool;
    pool.reserve(kMaxRerankCandidates + 4);
    while (!translation->exhausted() && pool.size() < kMaxRerankCandidates) {
      auto cand = translation->Peek();
      if (cand) pool.push_back(cand);
      translation->Next();
    }

    const bool tier3_active = IsTier3Active();
    if (!last_tier3_input_.empty() && cur_input != last_tier3_input_) {
      last_tier3_input_.clear();
    }
    const bool is_incomplete_trailing = (parse_kind == InputParseKind::kIncompleteTrailing);
    const bool tier3_on_demand = IsTier3OnDemand();
    bool tier3_ran = false;

    // 0. Hard-gated broken-input typo repair (triggers ONLY when raw ASCII input fails strict
    //    syllable/flypy parsing, e.g. broken neighbor key, double-tap, swap, or omission;
    //    skips backspace retraction, mid-syllable incomplete prefixes, intentional abbrevs,
    //    and inputs that already matched an exact full-span English word in songyan_en).
    std::vector<rime::an<rime::Candidate>> broken_repairs;
    if (can_broken_repair && !HasTopExactEnglishMatch(pool, cur_input.size())) {
      MaybeRepairBrokenInput(st.session, st.grammar, cur_input, pool, broken_repairs);
    }
    // When broken-input repair already produced top neural-ranked repairs, keep Rime's broken
    // fallback pool below them in Rime+.sygr order without spending a second neural pass and
    // evicting cand_pool on low-value fallback candidates.
    if (!broken_repairs.empty()) {
      std::unordered_set<std::string> seen;
      std::vector<rime::an<rime::Candidate>> merged;
      merged.reserve(broken_repairs.size() + pool.size());
      for (auto& c : broken_repairs) {
        if (seen.insert(c->text()).second) merged.push_back(std::move(c));
      }
      for (auto& c : pool) {
        if (seen.insert(c->text()).second) merged.push_back(std::move(c));
      }
      return rime::New<RerankedTranslation>(std::move(merged), translation);
    }

    if (pool.empty() || (pool.size() == 1 && !tier3_active && st.grammar == nullptr)) {
      return rime::New<RerankedTranslation>(std::move(pool), translation);
    }

    // Group by [start, end), auxiliary/completion status, sentence-vs-phrase kind, and
    // character length so incomplete abbreviations, different-length candidates, and
    // multi-segment Sentences (whose cumulative Poet weights live on a different scale than
    // single-word Phrases) never collide or jump ahead of Rime's exact matches.
    struct SpanGroup {
      size_t start;
      size_t end;
      bool is_aux;
      bool is_sentence;
      size_t char_len;
      std::vector<size_t> indices;
    };
    std::vector<SpanGroup> groups;
    for (size_t i = 0; i < pool.size(); ++i) {
      size_t s = pool[i]->start();
      size_t e = pool[i]->end();
      bool aux = IsAuxCandidateType(pool[i]->type());
      auto genuine = rime::Candidate::GetGenuineCandidate(pool[i]);
      bool is_sent = (genuine && genuine->type() == "sentence");
      size_t clen = CountUtf8Codepoints(pool[i]->text());
      bool placed = false;
      for (auto& g : groups) {
        if (g.start == s && g.end == e && g.is_aux == aux &&
            g.is_sentence == is_sent && g.char_len == clen) {
          g.indices.push_back(i);
          placed = true;
          break;
        }
      }
      if (!placed) {
        groups.push_back({s, e, aux, is_sent, clen, {i}});
      }
    }

    std::vector<rime::an<rime::Candidate>> reranked;
    reranked.reserve(pool.size() + 4);

    for (auto& g : groups) {
      if (g.is_aux) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      const bool is_primary_span =
          (!pool.empty() && g.start == pool[0]->start() && g.end == pool[0]->end());
      // Skip neural rerank on off-page shorter-span fallback groups and trailing 1-char groups:
      // Rime + .sygr already rank them cleanly, saving ~30-40% Tier-1 latency and preserving
      // cand_pool capacity for cross-keystroke incremental KV-cache reuse.
      if (!is_primary_span &&
          (g.char_len < 2 || g.indices.empty() || g.indices[0] >= kMaxSecondaryRerankStartRank)) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      const bool tier3_eligible =
          tier3_active && !tier3_ran && !is_deleting && !is_incomplete_trailing &&
          !g.indices.empty() &&
          (g.is_sentence || (tier3_surgical_ && is_primary_span)) &&
          g.char_len >= static_cast<size_t>(tier3_min_syllables_) &&
          g.char_len <= static_cast<size_t>(tier3_max_syllables_);

      const bool lattice_eligible =
          g.is_sentence && is_primary_span && !is_deleting && !is_incomplete_trailing &&
          st.grammar != nullptr && !g.indices.empty() && g.indices.size() <= 2 &&
          g.char_len >= 4 && g.char_len <= 24;

      if (g.indices.size() <= 1 && !tier3_eligible && !lattice_eligible) {
        for (size_t idx : g.indices) reranked.push_back(pool[idx]);
        continue;
      }

      // Extract Rime's natural-log Phrase weight (includes dict freq, userdb, grammar, and
      // typo-correction penalties like kCorrectionCredibility = -4.605) so typo-corrected
      // candidates never jump ahead of exact matches.
      const size_t orig_rime_count = g.indices.size();
      std::vector<double> rime_weights(orig_rime_count, 0.0);
      bool has_phrase_weights = false;
      double top_weight = -1e18;
      for (size_t rank = 0; rank < orig_rime_count; ++rank) {
        auto genuine = rime::Candidate::GetGenuineCandidate(pool[g.indices[rank]]);
        auto phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
        if (phrase) {
          has_phrase_weights = true;
          rime_weights[rank] = phrase->weight();
          if (rime_weights[rank] > top_weight) {
            top_weight = rime_weights[rank];
          }
        }
      }

      // Split non-sentence phrases into exact-match tier vs heavily penalized fallback tier
      // (e.g. typo corrections) when Phrase weights are present, preserving tier order.
      // Sentence candidates accumulate per-segment edge penalties whose spread easily exceeds
      // kCorrectionWeightGap without any typo, so keep sentences in a single tier.
      std::vector<size_t> tiers[2];
      for (size_t rank = 0; rank < orig_rime_count; ++rank) {
        int tier = (!g.is_sentence && has_phrase_weights &&
                    (top_weight - rime_weights[rank]) >= kCorrectionWeightGap)
                       ? 1
                       : 0;
        tiers[tier].push_back(rank);
      }

      bool is_pure_initials = false;
      if (schema_id_ == "songyan_pinyin" && is_primary_span && g.start == 0 &&
          g.end == cur_input.size() && g.char_len == cur_input.size() &&
          cur_input.size() >= 2 && cur_input.size() <= 8) {
        is_pure_initials = true;
        for (char ch : cur_input) {
          if (ch < 'a' || ch > 'z') {
            is_pure_initials = false;
            break;
          }
        }
      }

      for (int t = 0; t < 2; ++t) {
        const auto& tier_ranks = tiers[t];
        if (tier_ranks.empty()) continue;

        const bool can_tier3 = (t == 0 && tier3_eligible);
        const bool can_lattice = (t == 0 && lattice_eligible && tier_ranks.size() <= 2);
        if (tier_ranks.size() == 1 && !can_tier3 && !can_lattice && !is_pure_initials) {
          reranked.push_back(pool[g.indices[tier_ranks[0]]]);
          continue;
        }

        const auto now_tp = std::chrono::steady_clock::now();
        const bool suppression_active =
            (tier_ranks.size() >= 2) && !st.suppressed_candidate.empty() &&
            (now_tp < st.suppressed_until);
        bool has_ascii_in_tier = false;
        for (size_t rank : tier_ranks) {
          if (IsAsciiEnglishWord(pool[g.indices[rank]]->text())) {
            has_ascii_in_tier = true;
            break;
          }
        }

        // Empty-context pure-initial abbreviations (e.g. "mtzw", "dtz", "bhys"): Rime's
        // frequency dictionary beats unconditioned neural LM by +13.4%, so preserve Rime order
        // and save 100% of neural compute.
        if (t == 0 && is_pure_initials && st.context_utf8.empty() && !has_ascii_in_tier &&
            !suppression_active) {
          for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
          continue;
        }

        // High-confidence .sygr / Rime skip gate (empty context, non-ASCII phrases only):
        // when top-1 leads top-2 by >= sygr_skip_margin_ (default 10.0), skip the neural forward
        // pass with zero empirical accuracy loss (~16% compute/battery saved).
        if (t == 0 && !can_tier3 && !is_pure_initials && st.context_utf8.empty() &&
            !g.is_sentence && !has_ascii_in_tier && !suppression_active && has_phrase_weights &&
            st.grammar != nullptr && sygr_skip_margin_ > 0.0f && tier_ranks.size() >= 2) {
          double best_w = -1e18;
          double second_w = -1e18;
          for (size_t rank : tier_ranks) {
            double w = rime_weights[rank];
            if (w > best_w) {
              second_w = best_w;
              best_w = w;
            } else if (w > second_w) {
              second_w = w;
            }
          }
          if ((best_w - second_w) >= static_cast<double>(sygr_skip_margin_)) {
            for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
            continue;
          }
        }

        // 1. Score existing Rime candidates first (fast incremental cand_pool KV-cache).
        // While mid-syllable or on unrepaired broken fallback pools (e.g. an earlier typo plus
        // an unfinished trailing syllable), cap neural scoring to the top 6 visible candidates
        // so cand_pool is not thrashed mid-word.
        constexpr size_t kMaxPartialRerankCount = 6;
        const bool cap_rerank =
            is_incomplete_trailing || (parse_kind == InputParseKind::kBroken);
        const size_t score_n =
            cap_rerank ? std::min(tier_ranks.size(), kMaxPartialRerankCount)
                       : tier_ranks.size();
        std::vector<std::string> texts;
        std::vector<const char*> cstrs;
        texts.reserve(score_n);
        cstrs.reserve(score_n);
        for (size_t k = 0; k < score_n; ++k) {
          texts.push_back(pool[g.indices[tier_ranks[k]]]->text());
          cstrs.push_back(texts.back().c_str());
        }
        std::vector<float> lm_scores(score_n, -1e9f);
        if (sylm_score_candidates(st.session, cstrs.data(), cstrs.size(), lm_scores.data(),
                                  /*length_norm=*/0) != 0) {
          for (size_t rank : tier_ranks) reranked.push_back(pool[g.indices[rank]]);
          continue;
        }

        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(score_n + 4);
        const bool use_grammar_phrase_scale =
            !g.is_sentence && (st.grammar != nullptr) && !st.context_utf8.empty();
        float best_blended = -1e30f;
        float second_blended = -1e30f;
        float best_lm = -1e30f;
        size_t best_pool_idx = g.indices[tier_ranks[0]];
        for (size_t k = 0; k < score_n; ++k) {
          size_t rank = tier_ranks[k];
          size_t pool_idx = g.indices[rank];
          const auto& cand = pool[pool_idx];
          const std::string& ctext = cand->text();
          auto genuine = rime::Candidate::GetGenuineCandidate(cand);
          const std::string& ctype = genuine ? genuine->type() : cand->type();
          float w_prior = 0.0f;
          if (has_phrase_weights && !IsAsciiEnglishWord(ctext)) {
            float rel_w = std::max(kMinRelativeRimeWeight,
                                   static_cast<float>(rime_weights[rank] - top_weight));
            if (g.is_sentence) {
              w_prior = kSentenceRimePriorWeight * rel_w;
            } else if (use_grammar_phrase_scale) {
              w_prior = kPhraseWithGrammarPriorWeight * rel_w;
            } else {
              w_prior = rel_w;
            }
          }
          float user_bonus = (ctype == "user_phrase")
                                 ? kUserPhraseProtectionBonus
                                 : ((ctype == "hotword") ? kHotwordProtectionBonus : 0.0f);
          float recency_bonus = 0.0f;
          if (!st.session_phrase_counts.empty()) {
            auto rit = st.session_phrase_counts.find(ctext);
            if (rit != st.session_phrase_counts.end() && rit->second >= 2) {
              recency_bonus = std::min(
                  kSessionRecencyMaxBonus,
                  kSessionRecencyStepBonus * static_cast<float>(rit->second - 1));
            }
          }
          float reject_penalty =
              (suppression_active && ctext == st.suppressed_candidate)
                  ? kRejectedCandidatePenalty
                  : 0.0f;
          float blended = lm_scores[k] + w_prior + user_bonus + recency_bonus - reject_penalty -
                          kRimeRankPriorWeight * static_cast<float>(k);
          scored.push_back({blended, pool_idx});
          if (blended > best_blended) {
            second_blended = best_blended;
            best_blended = blended;
            best_lm = lm_scores[k];
            best_pool_idx = pool_idx;
          } else if (blended > second_blended) {
            second_blended = blended;
          }
        }

        // 1b. K-best sentence lattice supplement: Rime's Poet typically emits only 1 full-sentence
        //     path, capping N-best Oracle at ~61.5%. When Rime emits <= 2 full sentences, run
        //     in-filter Table+.sygr beam=6 Viterbi (~0.4 ms) to expose up to 5 alternative full
        //     paths and score them in one batched Trie-GEMM call before Tier-3 runs.
        if (t == 0 && g.is_sentence && is_primary_span && !is_deleting &&
            !is_incomplete_trailing && st.grammar != nullptr && tier_ranks.size() <= 2 &&
            g.char_len >= 4 && g.char_len <= 24) {
          MaybeSupplementSentenceLattice(st.session, st.grammar, g.start, g.end, g.char_len,
                                         best_pool_idx, best_lm, best_blended, g.indices, pool,
                                         scored);
        }

        // 2. Decide whether to invoke Tier-3 supplemental generation (zero threads in filter):
        //    - surgical mode (default, 5-8x faster): reads 0.003 ms per-char surprise profile from
        //      cand_pool and patches ONLY the 2-3 char surprise window via `sylm_patch_span`
        //      (handling both hard homophones and high-confidence neighbor-key collisions).
        //    - legacy full-regen mode (`tier3_surgical: false`): full `<PY>..<HZ>` regeneration.
        if (can_tier3) {
          if (tier3_surgical_) {
            bool allow_run = true;
            if (tier3_on_demand) {
              bool armed = st.tier3_trigger_armed.exchange(false, std::memory_order_acq_rel);
              bool same_input_reuse = (!cur_input.empty() && cur_input == last_tier3_input_);
              allow_run = armed || same_input_reuse;
            }
            if (allow_run) {
              if (MaybeSurgicalPatchTier3(st.session, g.start, g.end, g.char_len, best_pool_idx,
                                          best_lm, best_blended, g.indices, pool, scored)) {
                tier3_ran = true;
                if (tier3_on_demand && !cur_input.empty()) {
                  last_tier3_input_ = cur_input;
                }
              }
            }
          } else {
            bool should_run = false;
            if (tier3_on_demand) {
              bool armed = st.tier3_trigger_armed.exchange(false, std::memory_order_acq_rel);
              bool same_input_reuse = (!cur_input.empty() && cur_input == last_tier3_input_);
              should_run = armed || same_input_reuse;
            } else {
              bool high_conf = (tier_ranks.size() >= 2) && (tier3_sync_margin_ > 0.0) &&
                               ((best_blended - second_blended) >=
                                static_cast<float>(tier3_sync_margin_)) &&
                               ((best_lm / static_cast<float>(g.char_len)) >=
                                static_cast<float>(tier3_sync_min_avg_lm_));
              should_run = !high_conf;
            }
            if (should_run) {
              tier3_ran = true;
              if (tier3_on_demand && !cur_input.empty()) {
                last_tier3_input_ = cur_input;
              }
              const size_t before_sz = g.indices.size();
              MaybeSupplementTier3(st.session, g.start, g.end, g.char_len, g.indices, pool);
              const size_t n_added = g.indices.size() - before_sz;
              if (n_added > 0) {
                std::vector<std::string> add_texts;
                std::vector<const char*> add_cstrs;
                add_texts.reserve(n_added);
                add_cstrs.reserve(n_added);
                for (size_t a = 0; a < n_added; ++a) {
                  add_texts.push_back(pool[g.indices[before_sz + a]]->text());
                  add_cstrs.push_back(add_texts.back().c_str());
                }
                std::vector<float> add_lm(n_added, -1e9f);
                if (sylm_score_candidates(st.session, add_cstrs.data(), n_added, add_lm.data(),
                                          /*length_norm=*/0) == 0) {
                  for (size_t a = 0; a < n_added; ++a) {
                    size_t pool_idx = g.indices[before_sz + a];
                    float w_prior = 0.0f;
                    if (has_phrase_weights) {
                      auto genuine = rime::Candidate::GetGenuineCandidate(pool[pool_idx]);
                      if (auto ph = std::dynamic_pointer_cast<rime::Phrase>(genuine)) {
                        float rel_w = static_cast<float>(ph->weight() - top_weight);
                        w_prior = kSentenceRimePriorWeight * rel_w;
                      }
                    }
                    float blended = add_lm[a] + w_prior -
                                    kRimeRankPriorWeight * static_cast<float>(orig_rime_count);
                    scored.push_back({blended, pool_idx});
                  }
                }
              }
            }
          }
        }

        // 2b. Context-conditioned pure-initial expansion (e.g. "周累死了只想" + "tzfd" -> "躺着发呆"):
        //     only triggers when host context is non-empty, input is 3-6 pure initials, and no
        //     exact English match is at top-1. Promotes above Top-1 only by a strict +5.0 margin;
        //     otherwise surfaces right behind Top-1 so Top-5 doubles with zero Top-1 hijacks.
        if (t == 0 && is_pure_initials && !st.context_utf8.empty() && !is_deleting &&
            tier3_active && !tier3_on_demand && !tier3_ran && g.char_len >= 3 && g.char_len <= 6 &&
            !HasTopExactEnglishMatch(pool, cur_input.size())) {
          MaybeExpandContextInitials(st.session, st.grammar, cur_input, g.start, g.end, best_lm,
                                     best_blended, g.indices, pool, scored);
        }

        std::stable_sort(scored.begin(), scored.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& item : scored) {
          reranked.push_back(pool[item.second]);
        }
        for (size_t k = score_n; k < tier_ranks.size(); ++k) {
          reranked.push_back(pool[g.indices[tier_ranks[k]]]);
        }
      }
    }

    return rime::New<RerankedTranslation>(std::move(reranked), translation);
  }

 private:
  bool IsTier3Active() const {
    int mode = state().tier3_mode.load(std::memory_order_acquire);
    if (mode == 0) return false;
    if (mode == 1) return true;
    return schema_tier3_enabled_;
  }

  bool IsTier3OnDemand() const {
    int mode = state().tier3_on_demand_mode.load(std::memory_order_acquire);
    if (mode == 0) return false;
    if (mode == 1) return true;
    return schema_tier3_on_demand_;
  }

  bool EnsureDictionaryLoaded() {
    if (dict_attempted_) return dict_ != nullptr && dict_->loaded();
    dict_attempted_ = true;
    if (!engine_) return false;
    auto* comp = rime::Dictionary::Require("dictionary");
    if (!comp) return false;
    rime::Ticket dict_ticket(engine_, "translator");
    dict_.reset(comp->Create(dict_ticket));
    if (dict_ && !dict_->Load()) {
      dict_.reset();
    }
    return dict_ != nullptr && dict_->loaded();
  }

  const std::string& GetAllowedCharsForSyllableId(rime::SyllableId sid) {
    auto it = sid_chars_cache_.find(sid);
    if (it != sid_chars_cache_.end()) return it->second;
    // Table::QueryWords entries are sorted by descending weight; surgical Tier-3 only consumes
    // at most 48 exact / 24 neighbor characters, so capping at 96 avoids scanning hundreds of
    // rare CJK Extension entries on common syllables.
    constexpr size_t kMaxCachedCharsPerSyllable = 96;
    std::string chars;
    std::unordered_set<std::string> seen;
    seen.reserve(kMaxCachedCharsPerSyllable * 2);
    for (const auto& table : dict_->tables()) {
      if (!table || !table->IsOpen()) continue;
      rime::TableAccessor a = table->QueryWords(sid);
      while (!a.exhausted() && seen.size() < kMaxCachedCharsPerSyllable) {
        if (const auto* e = a.entry()) {
          std::string txt = table->GetEntryText(*e);
          if (CountUtf8Codepoints(txt) == 1 && seen.insert(txt).second) {
            chars.append(txt);
          }
        }
        a.Next();
      }
      if (seen.size() >= kMaxCachedCharsPerSyllable) break;
    }
    auto [ins_it, _] = sid_chars_cache_.emplace(sid, std::move(chars));
    return ins_it->second;
  }

  void EnsureSyllableReverseIndex() {
    if (syl_index_built_ || !dict_ || !dict_->primary_table()) return;
    syl_index_built_ = true;
    auto* tbl = dict_->primary_table().get();
    const bool need_flypy = (schema_id_ == "songyan_flypy");
    // Table syllable IDs are dense [0 .. syllabary_size); query until empty.
    for (rime::SyllableId sid = 0; sid < 2048; ++sid) {
      std::string syl = tbl->GetSyllableById(sid);
      if (syl.empty()) {
        if (sid > 600) break;
        continue;
      }
      // Exclude non-standard 1-letter abbrev tokens (keep only valid vowels a/e/o).
      if (syl.size() == 1 && syl[0] != 'a' && syl[0] != 'e' && syl[0] != 'o') {
        continue;
      }
      syl_to_id_.emplace(syl, sid);
      if (need_flypy) {
        std::string fc = CanonicalSyllableToFlypy(syl);
        if (fc.size() == 2) {
          flypy_to_sids_[fc].push_back(sid);
          // Estimate syllable log-frequency from top entry weight for omission repair ranking.
          rime::TableAccessor acc = tbl->QueryWords(sid);
          if (!acc.exhausted()) {
            if (const auto* e = acc.entry()) {
              float lf =
                  static_cast<float>(std::max<double>(0.0, static_cast<double>(e->weight)));
              auto it = flypy_logfreq_.find(fc);
              if (it == flypy_logfreq_.end() || lf > it->second) flypy_logfreq_[fc] = lf;
            }
          }
        }
      }
    }
  }

  // Forward/backward full-pinyin syllable reachability without 1-letter abbreviation fallback.
  void FullPinyinReach(const std::string& keys, std::vector<bool>& fwd,
                       std::vector<bool>& bwd) const {
    const size_t n = keys.size();
    constexpr size_t kMaxSyl = 6;
    fwd.assign(n + 1, false);
    fwd[0] = true;
    for (size_t i = 0; i < n; ++i) {
      if (!fwd[i]) continue;
      const size_t lim = std::min(kMaxSyl, n - i);
      for (size_t l = 1; l <= lim; ++l) {
        if (syl_to_id_.find(keys.substr(i, l)) != syl_to_id_.end()) fwd[i + l] = true;
      }
    }
    bwd.assign(n + 1, false);
    bwd[n] = true;
    for (size_t i = n; i-- > 0;) {
      const size_t lim = std::min(kMaxSyl, n - i);
      for (size_t l = 1; l <= lim; ++l) {
        if (bwd[i + l] && syl_to_id_.find(keys.substr(i, l)) != syl_to_id_.end()) {
          bwd[i] = true;
          break;
        }
      }
    }
  }

  bool ParseFullPinyinToSids(const std::string& keys,
                             std::vector<std::vector<rime::SyllableId>>& out_groups) const {
    const size_t n = keys.size();
    constexpr size_t kMaxSyl = 6;
    constexpr int kInf = 1000000;
    std::vector<int> dp(n + 1, kInf);
    std::vector<int> prev(n + 1, -1);
    std::vector<rime::SyllableId> prev_sid(n + 1, 0);
    dp[0] = 0;
    for (size_t i = 0; i < n; ++i) {
      if (dp[i] >= kInf) continue;
      const size_t lim = std::min(kMaxSyl, n - i);
      for (size_t l = 1; l <= lim; ++l) {
        auto it = syl_to_id_.find(keys.substr(i, l));
        if (it != syl_to_id_.end() && dp[i] + 1 < dp[i + l]) {
          dp[i + l] = dp[i] + 1;
          prev[i + l] = static_cast<int>(i);
          prev_sid[i + l] = it->second;
        }
      }
    }
    if (dp[n] >= kInf) return false;
    out_groups.clear();
    for (int cur = static_cast<int>(n); cur > 0; cur = prev[cur]) {
      out_groups.push_back({prev_sid[cur]});
    }
    std::reverse(out_groups.begin(), out_groups.end());
    return !out_groups.empty();
  }

  bool ParseFlypyToSids(const std::string& keys,
                        std::vector<std::vector<rime::SyllableId>>& out_groups) const {
    const size_t n = keys.size();
    if (n == 0 || (n % 2) != 0) return false;
    out_groups.clear();
    out_groups.reserve(n / 2);
    for (size_t i = 0; i < n; i += 2) {
      auto it = flypy_to_sids_.find(keys.substr(i, 2));
      if (it == flypy_to_sids_.end() || it->second.empty()) return false;
      out_groups.push_back(it->second);
    }
    return !out_groups.empty();
  }

  enum class InputParseKind { kOther, kCleanComplete, kIncompleteTrailing, kBroken };

  // Single-pass zero-I/O strict parse classification for Songyan Pinyin / Xiaohe schemas:
  //   - kCleanComplete: cleanly parses into complete syllables/pairs (skip broken repair).
  //   - kIncompleteTrailing: cleanly formed up to an unfinished trailing syllable (skip both
  //     broken repair and surgical Tier-3 while mid-syllable).
  //   - kBroken: fails strict parsing and is not a clean trailing prefix (eligible for repair).
  InputParseKind ClassifyInputParse(const std::string& cur_input) const {
    const bool is_flypy = (schema_id_ == "songyan_flypy");
    const bool is_full = (schema_id_ == "songyan_pinyin");
    if (!is_flypy && !is_full) return InputParseKind::kOther;

    const size_t n = cur_input.size();
    if (n < 2 || n > 48) return InputParseKind::kOther;
    for (char ch : cur_input) {
      if (ch < 'a' || ch > 'z') return InputParseKind::kOther;
    }

    const auto& tbl = GetStaticPinyinTables();
    if (is_flypy) {
      if ((n % 2) == 0) {
        for (size_t i = 0; i < n; i += 2) {
          if (tbl.flypy_codes.find(cur_input.substr(i, 2)) == tbl.flypy_codes.end()) {
            return InputParseKind::kBroken;
          }
        }
        return InputParseKind::kCleanComplete;
      }
      for (size_t i = 0; i + 1 < n; i += 2) {
        if (tbl.flypy_codes.find(cur_input.substr(i, 2)) == tbl.flypy_codes.end()) {
          return InputParseKind::kBroken;
        }
      }
      return InputParseKind::kIncompleteTrailing;
    }

    const size_t max_fwd = StaticFullPinyinMaxFwd(cur_input, tbl.full_syls);
    if (max_fwd == n) return InputParseKind::kCleanComplete;
    const size_t tail_len = n - max_fwd;
    if (tail_len > 0 && tail_len <= 5 &&
        tbl.full_prefixes.find(cur_input.substr(max_fwd)) != tbl.full_prefixes.end()) {
      return InputParseKind::kIncompleteTrailing;
    }
    return InputParseKind::kBroken;
  }

  // Fast phrase Viterbi decoder over dict_->tables() + .sygr (~0.25-0.45 ms, zero re-entrancy).
  void DecodeSyllableGroupsViterbi(const std::vector<std::vector<rime::SyllableId>>& groups,
                                   const SygrModel* grammar,
                                   std::vector<std::string>& out_sentences,
                                   size_t beam_width = 2) const {
    const size_t m = groups.size();
    if (m == 0 || m > 24 || !dict_) return;

    struct State {
      double score;
      std::string text;
      std::string last_word;
    };
    const size_t kBeam = std::clamp<size_t>(beam_width, 1, 8);
    std::vector<std::vector<State>> dp(m + 1);
    dp[0].push_back({0.0, "", ""});

    std::vector<std::pair<std::string, double>> cands;
    cands.reserve(16);

    for (size_t i = 0; i < m; ++i) {
      if (dp[i].empty()) continue;
      const size_t max_len = std::min<size_t>(4, m - i);
      for (size_t len = 1; len <= max_len; ++len) {
        cands.clear();
        // Expand syllable combinations for this length (typically 1..2 combos).
        std::vector<rime::Code> codes(1);
        for (size_t k = 0; k < len; ++k) {
          const auto& opts = groups[i + k];
          if (opts.size() == 1) {
            for (auto& c : codes) c.push_back(opts[0]);
          } else {
            std::vector<rime::Code> next_codes;
            next_codes.reserve(codes.size() * opts.size());
            for (const auto& c : codes) {
              for (rime::SyllableId sid : opts) {
                rime::Code nc = c;
                nc.push_back(sid);
                next_codes.push_back(std::move(nc));
                if (next_codes.size() >= 6) break;
              }
              if (next_codes.size() >= 6) break;
            }
            codes = std::move(next_codes);
          }
        }

        std::unordered_map<std::string, double> best_w;
        for (const auto& table : dict_->tables()) {
          if (!table || !table->IsOpen()) continue;
          for (const auto& code : codes) {
            rime::TableAccessor acc =
                (len == 1) ? table->QueryWords(code[0]) : table->QueryPhrases(code);
            size_t taken = 0;
            size_t scanned = 0;
            const size_t limit = (len == 1) ? 5 : 3;
            const size_t max_scan = (len > 3) ? 2048 : 48;
            while (!acc.exhausted() && taken < limit && scanned < max_scan) {
              ++scanned;
              // Table::QueryPhrases only indexes the first 3 syllables (Code::kIndexCodeMaxLength)
              // and returns the entire TailIndex bucket for len >= 4; verify extra_code exactly
              // before decoding text so 4-syllable lookups never match a different 4th syllable.
              if (len > 3) {
                const auto* ec = acc.extra_code();
                if (!ec || ec->size != len - 3) {
                  acc.Next();
                  continue;
                }
                bool match = true;
                for (size_t j = 0; j < len - 3; ++j) {
                  if (ec->at[j] != code[3 + j]) {
                    match = false;
                    break;
                  }
                }
                if (!match) {
                  acc.Next();
                  continue;
                }
              }
              if (const auto* e = acc.entry()) {
                std::string txt = table->GetEntryText(*e);
                if (!txt.empty() && CountUtf8Codepoints(txt) == len) {
                  auto it = best_w.find(txt);
                  if (it == best_w.end() || e->weight > it->second) {
                    best_w[txt] = e->weight;
                  }
                  ++taken;
                }
              }
              acc.Next();
            }
          }
        }
        if (best_w.empty()) continue;
        for (const auto& kv : best_w) cands.push_back(kv);
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        if (cands.size() > 4) cands.resize(4);

        const int is_rear = (i + len == m) ? 1 : 0;
        const double seg_pen = (len == 1) ? -2.8 : -0.6;
        for (const auto& st_prev : dp[i]) {
          for (const auto& cand : cands) {
            double gram = 0.0;
            if (grammar) {
              gram = sygr_query(grammar, st_prev.last_word.c_str(), cand.first.c_str(), is_rear);
            }
            double sc = st_prev.score + seg_pen + 0.35 * cand.second + gram;
            auto& bucket = dp[i + len];
            const std::string next_text = st_prev.text + cand.first;
            bool merged = false;
            for (auto& existing_st : bucket) {
              if (existing_st.text == next_text) {
                if (sc > existing_st.score) {
                  existing_st.score = sc;
                  existing_st.last_word = cand.first;
                }
                merged = true;
                break;
              }
            }
            if (!merged && (bucket.size() < kBeam || sc > bucket.back().score)) {
              bucket.push_back({sc, next_text, cand.first});
            }
            std::sort(bucket.begin(), bucket.end(),
                      [](const State& a, const State& b) { return a.score > b.score; });
            if (bucket.size() > kBeam) bucket.resize(kBeam);
          }
        }
      }
    }

    for (const auto& st_final : dp[m]) {
      if (!st_final.text.empty()) out_sentences.push_back(st_final.text);
    }
  }

  // Hard-gated broken-input typo repair (works for ALL tiers including Lite 18M, no Tier-3 needed):
  // Triggers ONLY when raw ASCII input fails strict syllable/flypy parsing, generates localized
  // 1-edit repairs, decodes via fast Table+.sygr Viterbi, and ranks in ONE batched Tier-1 call.
  void MaybeRepairBrokenInput(sylm_session_t* session, const SygrModel* grammar,
                              const std::string& cur_input,
                              const std::vector<rime::an<rime::Candidate>>& pool,
                              std::vector<rime::an<rime::Candidate>>& out_repairs) {
    const bool is_flypy = (schema_id_ == "songyan_flypy");
    const bool is_full = (schema_id_ == "songyan_pinyin");
    if (!is_flypy && !is_full) return;

    const size_t n = cur_input.size();
    if (n < 3 || n > 48) return;
    for (char ch : cur_input) {
      if (ch < 'a' || ch > 'z') return;
    }

    // Fast repeat-query cache (e.g., paging candidates)
    if (cur_input == last_repair_input_) {
      for (const auto& txt : last_repair_texts_) {
        out_repairs.push_back(
            rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair", 0, n, txt));
      }
      return;
    }

    if (!EnsureDictionaryLoaded()) return;
    EnsureSyllableReverseIndex();

    const auto& static_tbl = GetStaticPinyinTables();
    struct KeyRepair {
      std::string keys;
      float cost;
      int syl_count;
    };
    std::unordered_map<std::string, std::pair<float, int>> repair_map;
    auto add_repair = [&](const std::string& cand, float cost) {
      int sc = 0;
      if (is_flypy) {
        if (cand.empty() || (cand.size() % 2) != 0) return;
        for (size_t i = 0; i < cand.size(); i += 2) {
          if (flypy_to_sids_.find(cand.substr(i, 2)) == flypy_to_sids_.end()) return;
        }
        sc = static_cast<int>(cand.size() / 2);
      } else {
        sc = StaticFullPinyinMinSyls(cand, static_tbl.full_syls);
        if (sc <= 0) return;
      }
      auto it = repair_map.find(cand);
      if (it == repair_map.end() || cost < it->second.first) {
        repair_map[cand] = {cost, sc};
      }
    };

    if (is_flypy) {
      std::vector<std::vector<rime::SyllableId>> check;
      if (ParseFlypyToSids(cur_input, check)) return;  // Clean Xiaohe input: 0 ms fast exit!

      if ((n % 2) == 0) {
        std::vector<size_t> bad;
        for (size_t i = 0; i < n; i += 2) {
          if (flypy_to_sids_.find(cur_input.substr(i, 2)) == flypy_to_sids_.end()) {
            bad.push_back(i);
          }
        }
        if (bad.size() == 1) {
          size_t pos = bad[0];
          for (size_t off = 0; off < 2; ++off) {
            size_t p = pos + off;
            float dx = 0.0f, dy = 0.0f;
            GetAlignedTouchOffset(cur_input, p, dx, dy);
            for (const auto& nb : GetQwertyNeighbors(cur_input[p])) {
              std::string c = cur_input;
              c[p] = nb.key;
              add_repair(c, TouchAdjustedNeighborDist(cur_input[p], nb.key, nb.dist, dx, dy));
            }
          }
          for (size_t p = (pos > 0 ? pos - 1 : 0); p < std::min(n - 1, pos + 2); ++p) {
            if (cur_input[p] != cur_input[p + 1]) {
              std::string c = cur_input;
              std::swap(c[p], c[p + 1]);
              add_repair(c, 1.05f);
            }
          }
        } else if (bad.size() == 2 && bad[1] == bad[0] + 2) {
          size_t mid = bad[0] + 1;
          if (cur_input[mid] != cur_input[mid + 1]) {
            std::string c = cur_input;
            std::swap(c[mid], c[mid + 1]);
            add_repair(c, 1.05f);
          }
        }
      } else {
        // Odd length: single deletion (double-tap/graze) or frequency-ranked single insertion.
        std::vector<bool> pref_ok(n + 1, true), suff_ok(n + 1, true);
        for (size_t i = 2; i <= n; i += 2) {
          pref_ok[i] = pref_ok[i - 2] &&
                       (flypy_to_sids_.find(cur_input.substr(i - 2, 2)) != flypy_to_sids_.end());
        }
        for (size_t i = n - 2;; i -= 2) {
          suff_ok[i] = suff_ok[i + 2] &&
                       (flypy_to_sids_.find(cur_input.substr(i, 2)) != flypy_to_sids_.end());
          if (i < 2) break;
        }
        for (size_t p = 0; p < n; ++p) {
          size_t chunk_start = p - (p % 2);
          if (!pref_ok[chunk_start]) continue;
          std::string c = cur_input.substr(0, p) + cur_input.substr(p + 1);
          bool is_dup =
              (p > 0 && cur_input[p] == cur_input[p - 1]) ||
              (p + 1 < n && cur_input[p] == cur_input[p + 1]);
          add_repair(c, is_dup ? 0.80f : 1.05f);
        }
        for (size_t p = 0; p <= n; ++p) {
          if ((p % 2) == 0) {
            if (p < n && pref_ok[p] && suff_ok[p + 1]) {
              for (char ch = 'a'; ch <= 'z'; ++ch) {
                std::string code{ch, cur_input[p]};
                if (flypy_to_sids_.find(code) != flypy_to_sids_.end()) {
                  auto fit = flypy_logfreq_.find(code);
                  float lf = (fit != flypy_logfreq_.end()) ? std::min(16.0f, fit->second) : 5.0f;
                  add_repair(cur_input.substr(0, p) + ch + cur_input.substr(p),
                             1.85f - 0.04f * lf);
                }
              }
            }
          } else {
            if (pref_ok[p - 1] && suff_ok[p]) {
              for (char ch = 'a'; ch <= 'z'; ++ch) {
                std::string code{cur_input[p - 1], ch};
                if (flypy_to_sids_.find(code) != flypy_to_sids_.end()) {
                  auto fit = flypy_logfreq_.find(code);
                  float lf = (fit != flypy_logfreq_.end()) ? std::min(16.0f, fit->second) : 5.0f;
                  add_repair(cur_input.substr(0, p) + ch + cur_input.substr(p),
                             1.85f - 0.04f * lf);
                }
              }
            }
          }
        }
      }
    } else {
      // Full Pinyin (`songyan_pinyin`)
      std::vector<bool> fwd, bwd;
      FullPinyinReach(cur_input, fwd, bwd);
      if (fwd[n]) return;  // Clean full-pinyin input: fast exit!

      size_t max_fwd = 0;
      for (size_t i = n; i > 0; --i) {
        if (fwd[i]) { max_fwd = i; break; }
      }
      size_t min_bwd = n;
      for (size_t i = 0; i < n; ++i) {
        if (bwd[i]) { min_bwd = i; break; }
      }
      // Intentional abbreviation shield: skip strings like "jttqzbc" with mostly unparsed initials.
      if (max_fwd + (n - min_bwd) < n / 2) return;

      size_t lo = (std::min(max_fwd, min_bwd) > 6) ? (std::min(max_fwd, min_bwd) - 6) : 0;
      size_t hi = std::min(n, std::max(max_fwd, min_bwd) + 6);
      for (size_t p = lo; p < hi; ++p) {
        float dx = 0.0f, dy = 0.0f;
        GetAlignedTouchOffset(cur_input, p, dx, dy);
        for (const auto& nb : GetQwertyNeighbors(cur_input[p])) {
          std::string c = cur_input;
          c[p] = nb.key;
          add_repair(c, TouchAdjustedNeighborDist(cur_input[p], nb.key, nb.dist, dx, dy));
        }
        if (p + 1 < n && cur_input[p] != cur_input[p + 1]) {
          std::string c = cur_input;
          std::swap(c[p], c[p + 1]);
          add_repair(c, 1.05f);
        }
        bool is_dup =
            (p > 0 && cur_input[p] == cur_input[p - 1]) ||
            (p + 1 < n && cur_input[p] == cur_input[p + 1]);
        add_repair(cur_input.substr(0, p) + cur_input.substr(p + 1), is_dup ? 0.80f : 1.20f);
      }
      size_t ins_lo = (std::min(max_fwd, min_bwd) > 2) ? (std::min(max_fwd, min_bwd) - 2) : 0;
      size_t ins_hi = std::min(n, std::max(max_fwd, min_bwd) + 2);
      for (size_t p = ins_lo; p <= ins_hi; ++p) {
        for (char ch = 'a'; ch <= 'z'; ++ch) {
          add_repair(cur_input.substr(0, p) + ch + cur_input.substr(p), 1.35f);
        }
      }
    }

    if (repair_map.empty()) return;
    // Keep a balanced top-8 across non-insertion edits and omission insertions so cheaper
    // single-key deletions/substitutions never starve omission repairs (e.g. Xiaohe odd-length
    // omissions or Full Pinyin omitted vowels/consonants like "meiweti" -> "meiwenti").
    std::vector<KeyRepair> non_ins;
    std::vector<KeyRepair> ins_only;
    non_ins.reserve(repair_map.size());
    ins_only.reserve(repair_map.size());
    for (const auto& kv : repair_map) {
      KeyRepair kr{kv.first, kv.second.first, kv.second.second};
      if (kr.keys.size() > n) {
        ins_only.push_back(std::move(kr));
      } else {
        non_ins.push_back(std::move(kr));
      }
    }
    auto cmp_repair = [&](const KeyRepair& a, const KeyRepair& b) {
      float sa = a.cost + (is_flypy ? 0.0f : 0.18f * static_cast<float>(a.syl_count));
      float sb = b.cost + (is_flypy ? 0.0f : 0.18f * static_cast<float>(b.syl_count));
      return sa < sb;
    };
    std::sort(non_ins.begin(), non_ins.end(), cmp_repair);
    std::sort(ins_only.begin(), ins_only.end(), cmp_repair);

    std::vector<KeyRepair> ranked;
    ranked.reserve(8);
    const size_t ins_quota = is_flypy ? 5 : 3;
    const size_t non_ins_take = std::min(non_ins.size(), 8 - std::min(ins_only.size(), ins_quota));
    for (size_t i = 0; i < non_ins_take; ++i) ranked.push_back(std::move(non_ins[i]));
    const size_t ins_take = std::min(ins_only.size(), 8 - ranked.size());
    for (size_t i = 0; i < ins_take; ++i) ranked.push_back(std::move(ins_only[i]));
    for (size_t i = non_ins_take; i < non_ins.size() && ranked.size() < 8; ++i) {
      ranked.push_back(std::move(non_ins[i]));
    }

    // Decode top-8 repaired keystrings via fast in-filter Table+.sygr Viterbi: take the best
    // sentence from every ranked keystring first so earlier keystrings never crowd out later
    // omission insertions, then backfill runner-up beam hypotheses up to 10 unique sentences.
    std::unordered_map<std::string, float> cand_cost;
    std::vector<std::string> ordered_texts;
    std::vector<std::pair<std::string, float>> secondary_texts;
    ordered_texts.reserve(10);
    std::vector<std::vector<rime::SyllableId>> groups;
    std::vector<std::string> decoded;
    for (const auto& kr : ranked) {
      bool ok = is_flypy ? ParseFlypyToSids(kr.keys, groups)
                         : ParseFullPinyinToSids(kr.keys, groups);
      if (!ok) continue;
      decoded.clear();
      DecodeSyllableGroupsViterbi(groups, grammar, decoded);
      for (size_t di = 0; di < decoded.size(); ++di) {
        const std::string& s = decoded[di];
        if (di == 0) {
          auto it = cand_cost.find(s);
          if (it == cand_cost.end()) {
            cand_cost[s] = kr.cost;
            ordered_texts.push_back(s);
          } else if (kr.cost < it->second) {
            it->second = kr.cost;
          }
        } else {
          secondary_texts.push_back({s, kr.cost});
        }
      }
    }
    for (const auto& [s, cost] : secondary_texts) {
      auto it = cand_cost.find(s);
      if (it == cand_cost.end()) {
        if (ordered_texts.size() < 10) {
          cand_cost[s] = cost;
          ordered_texts.push_back(s);
        }
      } else if (cost < it->second) {
        it->second = cost;
      }
    }
    if (ordered_texts.empty()) return;

    std::vector<std::string> texts = std::move(ordered_texts);
    std::vector<const char*> cstrs;
    cstrs.reserve(texts.size());
    for (const auto& s : texts) cstrs.push_back(s.c_str());
    std::vector<float> lm_scores(texts.size(), -1e9f);
    if (sylm_score_candidates(session, cstrs.data(), cstrs.size(), lm_scores.data(), 0) != 0) {
      return;
    }

    std::vector<std::pair<float, size_t>> best;
    best.reserve(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
      size_t clen = std::max<size_t>(1, CountUtf8Codepoints(texts[i]));
      float adj = (lm_scores[i] - 1.2f * cand_cost[texts[i]]) / static_cast<float>(clen);
      best.push_back({adj, i});
    }
    std::sort(best.begin(), best.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // If Rime's pool[0] already produced the #1 neural repair, do not override pool[0] with
    // a lower-scoring #2 repair.
    const size_t emit_n = std::min<size_t>(2, best.size());
    last_repair_input_ = cur_input;
    last_repair_texts_.clear();
    if (!best.empty() && !pool.empty() && pool[0]->text() == texts[best[0].second]) {
      return;
    }
    for (size_t i = 0; i < emit_n; ++i) {
      const std::string& txt = texts[best[i].second];
      if (!pool.empty() && pool[0]->text() == txt) continue;
      last_repair_texts_.push_back(txt);
      out_repairs.push_back(
          rime::New<rime::SimpleCandidate>("songyan_lm_typo_repair", 0, n, txt));
    }
  }

  // Surgical KV-cached local Tier-3 (Mode 5a + Mode 5b, up to 2 passes):
  //   1. Reads 0.003 ms per-char conditional logP profile of Tier-1's winner from cand_pool.
  //   2. Exits immediately if no sharp surprise spike (`min_step >= tier3_patch_spike_thresh_`).
  //   3. Picks a directional 2-3 char window expanding toward the more-surprised neighbor so
  //      broken 2-char words (`添堵` -> `甜度`) are covered rather than grabbing a fluent prefix.
  //   4. Unions exact syllable chars (penalty 0) with 1-edit QWERTY neighbor chars (penalty -2.6*d)
  //      and promotes ONLY when beating Tier-1 top-1 by a strict anti-hijack margin (with a local
  //      .sygr known-word guard against hijacking valid slang/entities into OOV homophones).
  //   5. When pass 1 succeeds, runs at most one follow-up pass to repair a second independent error.
  bool MaybeSurgicalPatchTier3(sylm_session_t* session, size_t span_start, size_t span_end,
                               size_t char_len, size_t best_pool_idx, float best_lm,
                               float best_blended, std::vector<size_t>& indices,
                               std::vector<rime::an<rime::Candidate>>& pool,
                               std::vector<std::pair<float, size_t>>& scored) {
    if (char_len < 2 || char_len > 32) return false;
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[best_pool_idx]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match()) return false;

    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return false;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 4);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    std::string cur_text = pool[best_pool_idx]->text();
    float cur_lm = best_lm;
    float cur_blended = best_blended;
    bool added_any = false;
    SygrModel* grammar = state().grammar;

    for (int pass = 0; pass < 2; ++pass) {
      std::vector<size_t> cp_offs = Utf8CodepointOffsets(cur_text);
      if (cp_offs.size() != char_len + 1) break;

      std::vector<float> prof(char_len, 0.0f);
      int n_prof = sylm_score_token_profile(session, cur_text.c_str(), prof.data(), char_len);
      if (n_prof != static_cast<int>(char_len)) break;

      size_t worst_idx = 0;
      for (size_t i = 1; i < char_len; ++i) {
        if (prof[i] < prof[worst_idx]) worst_idx = i;
      }
      if (prof[worst_idx] >= tier3_patch_spike_thresh_) {
        break;  // High-confidence fluent sentence: 0.003 ms fast exit (no dict load)!
      }

      if (!EnsureDictionaryLoaded()) break;
      if (dict_->tables().empty() || !dict_->primary_table()) break;

      // Directional 2-char (or 3-char when both sides spike) window around worst_idx.
      size_t w_start = 0;
      size_t w_end = char_len;
      if (worst_idx == 0) {
        w_start = 0;
        w_end = std::min<size_t>(char_len, 2);
      } else if (worst_idx + 1 >= char_len) {
        w_start = (char_len >= 2) ? (char_len - 2) : 0;
        w_end = char_len;
      } else {
        const float left_p = prof[worst_idx - 1];
        const float right_p = prof[worst_idx + 1];
        if (left_p < -4.5f && right_p < -4.5f) {
          w_start = worst_idx - 1;
          w_end = worst_idx + 2;
        } else if (right_p < left_p) {
          w_start = worst_idx;
          w_end = worst_idx + 2;
        } else {
          w_start = worst_idx - 1;
          w_end = worst_idx + 1;
        }
      }
      const size_t w_len = w_end - w_start;
      if (w_len == 0 || w_len > 4) break;

      const std::string prefix = cur_text.substr(0, cp_offs[w_start]);
      const std::string suffix = cur_text.substr(cp_offs[w_end]);
      const std::string orig_win = cur_text.substr(cp_offs[w_start], cp_offs[w_end] - cp_offs[w_start]);
      const bool orig_win_known_in_sygr =
          (grammar != nullptr) && (sygr_query(grammar, "", orig_win.c_str(), 0) > -10.0);

      const bool allow_neighbor_this_pass = tier3_neighbor_patch_ && (prof[worst_idx] < -7.5f);
      if (allow_neighbor_this_pass) EnsureSyllableReverseIndex();

      // Compute syllable-to-input offsets when touch trace aligns with current composition.
      const std::string cur_input =
          (engine_ && engine_->context()) ? engine_->context()->input() : std::string();
      const bool has_aligned_touch =
          allow_neighbor_this_pass && !cur_input.empty() &&
          state().touch_trace.size() == cur_input.size();
      std::vector<size_t> syl_input_offs;
      if (has_aligned_touch && dict_->primary_table()) {
        const bool is_flypy = (schema_id_ == "songyan_flypy");
        syl_input_offs.reserve(char_len + 1);
        size_t acc = 0;
        bool ok_offs = true;
        for (size_t j = 0; j < char_len; ++j) {
          syl_input_offs.push_back(acc);
          if (is_flypy) {
            acc += 2;
          } else {
            std::string s = dict_->primary_table()->GetSyllableById(code[j]);
            if (s.empty()) { ok_offs = false; break; }
            acc += s.size();
          }
        }
        if (ok_offs && acc == cur_input.size()) {
          syl_input_offs.push_back(acc);
        } else {
          syl_input_offs.clear();
        }
      }

      std::vector<const char*> allow_ptrs(w_len);
      std::vector<const float*> pen_ptrs(w_len);
      std::vector<const CachedSurgicalAllow*> cached_entries(w_len, nullptr);
      std::vector<CachedSurgicalAllow> touch_entries(w_len);

      bool allow_ok = true;
      for (size_t k = 0; k < w_len; ++k) {
        const CachedSurgicalAllow* entry = nullptr;
        if (!syl_input_offs.empty() &&
            BuildTouchAwareSurgicalAllow(code[w_start + k], cur_input, syl_input_offs[w_start + k],
                                         touch_entries[k])) {
          entry = &touch_entries[k];
        } else {
          entry = GetSurgicalAllowForSyllableId(code[w_start + k], allow_neighbor_this_pass);
        }
        if (!entry || entry->chars.empty()) {
          allow_ok = false;
          break;
        }
        cached_entries[k] = entry;
        allow_ptrs[k] = entry->chars.c_str();
        pen_ptrs[k] = entry->pens.data();
      }
      if (!allow_ok) break;

      sylm_hypothesis_t hyps[8] = {};
      int n_hyps = sylm_patch_span(session, prefix.c_str(), allow_ptrs.data(), pen_ptrs.data(),
                                   w_len, suffix.c_str(), tier3_beam_width_, tier3_top_k_, hyps);
      if (n_hyps <= 0) break;

      std::string best_pass_text;
      float best_pass_blended = cur_blended;
      bool pass_added = false;
      for (int i = 0; i < n_hyps; ++i) {
        if (hyps[i].text[0] == '\0') continue;
        std::string txt(hyps[i].text);
        if (txt == cur_text) continue;
        std::vector<size_t> h_offs = Utf8CodepointOffsets(txt);
        if (h_offs.size() != char_len + 1) continue;
        if (!existing.insert(txt).second) continue;

        bool used_neighbor = false;
        for (size_t k = 0; k < w_len; ++k) {
          size_t pos = w_start + k;
          std::string ch = txt.substr(h_offs[pos], h_offs[pos + 1] - h_offs[pos]);
          if (cached_entries[k]->exact_set.find(ch) == cached_entries[k]->exact_set.end()) {
            used_neighbor = true;
            break;
          }
        }
        if (!used_neighbor && char_len < 3) {
          // 2-char exact words are already enumerated by Rime's dictionary + Tier-1 reranking;
          // skipping homophone-only patching prevents short-word hijacks like 谢谢 -> 蟹蟹.
          continue;
        }
        float req_margin = used_neighbor ? tier3_typo_margin_ : tier3_homophone_margin_;
        if (orig_win_known_in_sygr) {
          if (used_neighbor) {
            // Guard known .sygr phrases (e.g. 拖着, 显眼, 图个) against neighbor-key hijacks.
            req_margin += 1.5f;
          } else {
            const std::string new_win =
                txt.substr(h_offs[w_start], h_offs[w_end] - h_offs[w_start]);
            if (sygr_query(grammar, "", new_win.c_str(), 0) <= -13.0) {
              // Guard valid .sygr slang/entities (e.g. 显眼包, 端侧) against OOV homophone hijacks.
              req_margin += 1.5f;
            }
          }
        }
        const float gain = hyps[i].score - cur_lm;
        if (gain <= req_margin) {
          continue;
        }

        auto entry = rime::New<rime::DictEntry>();
        entry->text = txt;
        entry->code = code;
        entry->preedit = top_phrase->preedit();
        entry->weight = top_phrase->weight() + tier3_prior_offset_;
        auto cand = rime::New<rime::Phrase>(
            top_phrase->language(), used_neighbor ? "songyan_lm_patch" : "songyan_lm_tier3",
            span_start, span_end, entry);
        size_t new_pool_idx = pool.size();
        indices.push_back(new_pool_idx);
        pool.push_back(std::move(cand));
        const float promoted = cur_blended + (gain - req_margin) + 0.01f;
        scored.push_back({promoted, new_pool_idx});
        added_any = true;
        pass_added = true;
        if (promoted > best_pass_blended) {
          best_pass_blended = promoted;
          best_pass_text = std::move(txt);
        }
      }
      if (!pass_added || best_pass_text.empty() || pass == 1) {
        break;
      }
      // Warm cand_pool with the pass-1 winner so pass 2 can read its updated token profile.
      const char* p2_cstr = best_pass_text.c_str();
      float p2_lm = -1e9f;
      if (sylm_score_candidates(session, &p2_cstr, 1, &p2_lm, /*length_norm=*/0) != 0) {
        break;
      }
      cur_text = std::move(best_pass_text);
      cur_lm = p2_lm;
      cur_blended = best_pass_blended;
    }
    return added_any;
  }

  // Exposes K-best full-sentence paths from Table+.sygr beam=6 Viterbi when Rime's Poet only
  // emitted 1-2 sentences, raising full-sentence Oracle from ~61.5% to ~73.0% (~0.4 ms) and
  // promoting a lattice path above Top-1 only when beating Rime Top-1 by >= 3.2 logP (0 hijacks).
  void MaybeSupplementSentenceLattice(sylm_session_t* session, const SygrModel* grammar,
                                      size_t span_start, size_t span_end, size_t char_len,
                                      size_t& best_pool_idx, float& best_lm, float& best_blended,
                                      std::vector<size_t>& indices,
                                      std::vector<rime::an<rime::Candidate>>& pool,
                                      std::vector<std::pair<float, size_t>>& scored) {
    if (!grammar || char_len < 4 || char_len > 24 || indices.empty()) return;
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[best_pool_idx]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match()) return;
    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return;
    if (!EnsureDictionaryLoaded()) return;

    std::vector<std::vector<rime::SyllableId>> groups;
    groups.reserve(char_len);
    for (rime::SyllableId sid : code) {
      groups.push_back({sid});
    }
    std::vector<std::string> decoded;
    DecodeSyllableGroupsViterbi(groups, grammar, decoded, /*beam_width=*/6);
    if (decoded.empty()) return;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 8);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    std::vector<std::string> novel;
    novel.reserve(5);
    for (const auto& s : decoded) {
      if (CountUtf8Codepoints(s) == char_len && existing.insert(s).second) {
        novel.push_back(s);
        if (novel.size() >= 5) break;
      }
    }
    if (novel.empty()) return;

    std::vector<const char*> cstrs;
    cstrs.reserve(novel.size());
    for (const auto& s : novel) cstrs.push_back(s.c_str());
    std::vector<float> lm_scores(novel.size(), -1e9f);
    if (sylm_score_candidates(session, cstrs.data(), novel.size(), lm_scores.data(),
                              /*length_norm=*/0) != 0) {
      return;
    }

    constexpr float kLatticePromoteMargin = 3.2f;
    const float base_lm = best_lm;
    const float base_blended = best_blended;
    for (size_t i = 0; i < novel.size(); ++i) {
      auto entry = rime::New<rime::DictEntry>();
      entry->text = novel[i];
      entry->code = code;
      entry->preedit = top_phrase->preedit();
      entry->weight = top_phrase->weight();
      auto cand = rime::New<rime::Phrase>(top_phrase->language(), "songyan_lm_lattice", span_start,
                                          span_end, entry);
      size_t new_pool_idx = pool.size();
      indices.push_back(new_pool_idx);
      pool.push_back(std::move(cand));

      const float gain = lm_scores[i] - base_lm;
      float rank_score = base_blended - 0.10f - 0.01f * static_cast<float>(i);
      if (gain >= kLatticePromoteMargin) {
        rank_score = base_blended + (gain - kLatticePromoteMargin) + 0.01f;
        if (rank_score > best_blended) {
          best_blended = rank_score;
          best_lm = lm_scores[i];
          best_pool_idx = new_pool_idx;
        }
      }
      scored.push_back({rank_score, new_pool_idx});
    }
  }

  // Lazily builds top-80 frequent single Hanzi per initial letter ('a'..'z') for context-conditioned
  // pure-initial expansion (~1-2 ms one-time cost, ranked by .sygr unigram when available).
  void EnsureInitialAllowTable(const SygrModel* grammar) {
    if (initial_allow_built_ && (grammar == nullptr || initial_allow_has_grammar_)) return;
    if (!EnsureDictionaryLoaded()) return;
    if (!dict_ || !dict_->primary_table()) return;
    initial_allow_built_ = true;
    initial_allow_has_grammar_ = (grammar != nullptr);
    EnsureSyllableReverseIndex();

    std::unordered_set<std::string> per_init[26];
    for (const auto& [syl, sid] : syl_to_id_) {
      if (syl.empty() || syl[0] < 'a' || syl[0] > 'z') continue;
      int idx = syl[0] - 'a';
      const std::string& chars = GetAllowedCharsForSyllableId(sid);
      std::vector<size_t> offs = Utf8CodepointOffsets(chars);
      const size_t limit = std::min<size_t>(offs.size() > 0 ? offs.size() - 1 : 0, 24);
      for (size_t i = 0; i < limit; ++i) {
        per_init[idx].insert(chars.substr(offs[i], offs[i + 1] - offs[i]));
      }
    }
    constexpr size_t kMaxCharsPerInitial = 80;
    for (int idx = 0; idx < 26; ++idx) {
      if (per_init[idx].empty()) continue;
      std::vector<std::pair<double, std::string>> ranked;
      ranked.reserve(per_init[idx].size());
      for (const auto& ch : per_init[idx]) {
        double score = grammar ? sygr_query(grammar, "", ch.c_str(), 0) : 0.0;
        ranked.push_back({score, ch});
      }
      std::sort(ranked.begin(), ranked.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });
      const size_t take = std::min(ranked.size(), kMaxCharsPerInitial);
      initial_allow_cache_[idx].clear();
      for (size_t i = 0; i < take; ++i) {
        initial_allow_cache_[idx].append(ranked[i].second);
      }
    }
  }

  void MaybeExpandContextInitials(sylm_session_t* session, const SygrModel* grammar,
                                  const std::string& cur_input, size_t span_start, size_t span_end,
                                  float best_lm, float best_blended, std::vector<size_t>& indices,
                                  std::vector<rime::an<rime::Candidate>>& pool,
                                  std::vector<std::pair<float, size_t>>& scored) {
    const size_t n = cur_input.size();
    if (n < 3 || n > 6) return;
    EnsureInitialAllowTable(grammar);

    std::vector<const char*> allow_ptrs(n);
    for (size_t i = 0; i < n; ++i) {
      int idx = cur_input[i] - 'a';
      if (idx < 0 || idx >= 26 || initial_allow_cache_[idx].empty()) return;
      allow_ptrs[i] = initial_allow_cache_[idx].c_str();
    }

    sylm_hypothesis_t hyps[6] = {};
    int n_hyps = sylm_patch_span(session, "", allow_ptrs.data(), nullptr, n, "",
                                 /*beam_width=*/6, /*top_k=*/4, hyps);
    if (n_hyps <= 0) return;

    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2 + 4);
    for (size_t idx : indices) existing.insert(pool[idx]->text());

    constexpr float kInitialPromoteMargin = 5.0f;
    int added = 0;
    for (int i = 0; i < n_hyps && added < 2; ++i) {
      if (hyps[i].text[0] == '\0') continue;
      std::string txt(hyps[i].text);
      if (CountUtf8Codepoints(txt) != n) continue;
      if (!existing.insert(txt).second) continue;

      auto cand =
          rime::New<rime::SimpleCandidate>("songyan_lm_initials", span_start, span_end, txt);
      size_t new_pool_idx = pool.size();
      indices.push_back(new_pool_idx);
      pool.push_back(std::move(cand));

      const float gain = hyps[i].score - best_lm;
      const float rank_score = (gain >= kInitialPromoteMargin)
                                   ? (best_blended + (gain - kInitialPromoteMargin) + 0.01f)
                                   : (best_blended - 0.05f - 0.01f * static_cast<float>(added));
      scored.push_back({rank_score, new_pool_idx});
      ++added;
    }
  }

  // Runs legacy whole-sentence Tier-3 constrained pinyin-to-hanzi generation (`tier3_surgical: false`).
  void MaybeSupplementTier3(sylm_session_t* session, size_t span_start, size_t span_end,
                            size_t char_len, std::vector<size_t>& indices,
                            std::vector<rime::an<rime::Candidate>>& pool) {
    auto genuine = rime::Candidate::GetGenuineCandidate(pool[indices[0]]);
    auto top_phrase = std::dynamic_pointer_cast<rime::Phrase>(genuine);
    if (!top_phrase || !top_phrase->is_exact_match() || !EnsureDictionaryLoaded()) return;
    if (dict_->tables().empty() || !dict_->primary_table()) return;

    const rime::Code& code = top_phrase->code();
    if (code.size() != char_len) return;

    std::vector<std::string> syl_strs;
    std::vector<const char*> syl_ptrs;
    std::vector<const char*> allow_ptrs;
    syl_strs.reserve(code.size());
    syl_ptrs.reserve(code.size());
    allow_ptrs.reserve(code.size());
    for (rime::SyllableId sid : code) {
      std::string syl = dict_->primary_table()->GetSyllableById(sid);
      if (syl.empty()) return;
      const std::string& allowed = GetAllowedCharsForSyllableId(sid);
      if (allowed.empty()) return;
      syl_strs.push_back(std::move(syl));
      allow_ptrs.push_back(allowed.c_str());
    }
    for (const auto& s : syl_strs) syl_ptrs.push_back(s.c_str());

    sylm_hypothesis_t hyps[8] = {};
    int n_hyps = sylm_generate_from_pinyin(session, syl_ptrs.data(), allow_ptrs.data(),
                                           syl_ptrs.size(), tier3_beam_width_, tier3_top_k_, hyps);
    if (n_hyps <= 0) return;

    double min_weight = top_phrase->weight();
    std::unordered_set<std::string> existing;
    existing.reserve(indices.size() * 2);
    for (size_t idx : indices) {
      existing.insert(pool[idx]->text());
      auto g = rime::Candidate::GetGenuineCandidate(pool[idx]);
      if (auto p = std::dynamic_pointer_cast<rime::Phrase>(g)) {
        if (p->weight() < min_weight) min_weight = p->weight();
      }
    }

    const std::string preedit = top_phrase->preedit();
    for (int i = 0; i < n_hyps; ++i) {
      if (hyps[i].text[0] == '\0') continue;
      std::string txt(hyps[i].text);
      if (CountUtf8Codepoints(txt) != char_len) continue;
      if (!existing.insert(txt).second) continue;

      auto entry = rime::New<rime::DictEntry>();
      entry->text = std::move(txt);
      entry->code = code;
      entry->preedit = preedit;
      entry->weight = min_weight + tier3_prior_offset_;
      auto cand = rime::New<rime::Phrase>(top_phrase->language(), "songyan_lm_tier3", span_start,
                                          span_end, entry);
      indices.push_back(pool.size());
      pool.push_back(std::move(cand));
    }
  }

  struct CachedSurgicalAllow {
    std::string chars;
    std::vector<float> pens;
    std::unordered_set<std::string> exact_set;
  };

  // Builds a touch-coordinate-adjusted surgical allow set for a single syllable position so
  // neighbor edits in the direction the finger slipped receive a continuous Gaussian penalty
  // rather than a static key-center distance.
  bool BuildTouchAwareSurgicalAllow(rime::SyllableId sid, const std::string& cur_input,
                                    size_t input_offset, CachedSurgicalAllow& out) {
    if (!dict_ || !dict_->primary_table()) return false;
    const std::string& exact_chars = GetAllowedCharsForSyllableId(sid);
    if (exact_chars.empty()) return false;

    out.chars.clear();
    out.pens.clear();
    out.exact_set.clear();
    std::unordered_map<std::string, float> char_pen;
    auto append_chars = [](const std::string& chars_utf8, float pen, size_t max_take,
                           std::unordered_map<std::string, float>& best_pen,
                           std::unordered_set<std::string>* exact_out) {
      std::vector<size_t> offs = Utf8CodepointOffsets(chars_utf8);
      size_t n_ch = offs.size() > 0 ? (offs.size() - 1) : 0;
      size_t take = std::min(n_ch, max_take);
      for (size_t i = 0; i < take; ++i) {
        std::string ch = chars_utf8.substr(offs[i], offs[i + 1] - offs[i]);
        auto it = best_pen.find(ch);
        if (it == best_pen.end() || pen > it->second) best_pen[ch] = pen;
        if (exact_out) exact_out->insert(ch);
      }
    };

    append_chars(exact_chars, 0.0f, 48, char_pen, &out.exact_set);

    constexpr float kNbrPenaltyScale = 2.6f;
    const bool is_flypy = (schema_id_ == "songyan_flypy");
    std::string syl = dict_->primary_table()->GetSyllableById(sid);
    if (!syl.empty()) {
      if (is_flypy) {
        std::string fc = CanonicalSyllableToFlypy(syl);
        if (fc.size() == 2 && input_offset + 2 <= cur_input.size()) {
          for (size_t off = 0; off < 2; ++off) {
            float dx = 0.0f, dy = 0.0f;
            if (cur_input[input_offset + off] == fc[off]) {
              GetAlignedTouchOffset(cur_input, input_offset + off, dx, dy);
            }
            for (const auto& nb : GetQwertyNeighbors(fc[off])) {
              std::string mut = fc;
              mut[off] = nb.key;
              auto fit = flypy_to_sids_.find(mut);
              if (fit == flypy_to_sids_.end()) continue;
              const float adj_d = TouchAdjustedNeighborDist(fc[off], nb.key, nb.dist, dx, dy);
              for (rime::SyllableId nsid : fit->second) {
                append_chars(GetAllowedCharsForSyllableId(nsid), -kNbrPenaltyScale * adj_d, 24,
                             char_pen, nullptr);
              }
            }
          }
          if (fc[0] != fc[1]) {
            std::string sw{fc[1], fc[0]};
            auto fit = flypy_to_sids_.find(sw);
            if (fit != flypy_to_sids_.end()) {
              for (rime::SyllableId nsid : fit->second) {
                append_chars(GetAllowedCharsForSyllableId(nsid), -kNbrPenaltyScale * 1.05f, 24,
                             char_pen, nullptr);
              }
            }
          }
        }
      } else if (input_offset + syl.size() <= cur_input.size()) {
        for (size_t off = 0; off < syl.size(); ++off) {
          float dx = 0.0f, dy = 0.0f;
          if (cur_input[input_offset + off] == syl[off]) {
            GetAlignedTouchOffset(cur_input, input_offset + off, dx, dy);
          }
          for (const auto& nb : GetQwertyNeighbors(syl[off])) {
            std::string mut = syl;
            mut[off] = nb.key;
            if (mut == syl) continue;
            auto sit = syl_to_id_.find(mut);
            if (sit != syl_to_id_.end()) {
              const float adj_d = TouchAdjustedNeighborDist(syl[off], nb.key, nb.dist, dx, dy);
              append_chars(GetAllowedCharsForSyllableId(sit->second), -kNbrPenaltyScale * adj_d,
                           24, char_pen, nullptr);
            }
          }
        }
      }
    }

    std::vector<std::pair<std::string, float>> ranked(char_pen.begin(), char_pen.end());
    std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
      if (a.second != b.second) return a.second > b.second;
      return a.first < b.first;
    });
    for (const auto& kv : ranked) {
      out.chars.append(kv.first);
      out.pens.push_back(kv.second);
    }
    return !out.chars.empty();
  }

  // Lazily builds and caches exact (+ optional 1-edit QWERTY neighbor) allowed characters and
  // prior penalties per syllable ID, avoiding per-trigger dictionary scans and hash-map rebuilds.
  const CachedSurgicalAllow* GetSurgicalAllowForSyllableId(rime::SyllableId sid,
                                                           bool include_neighbors) {
    auto& cache = include_neighbors ? sid_neighbor_allow_cache_ : sid_exact_allow_cache_;
    auto cit = cache.find(sid);
    if (cit != cache.end()) return &cit->second;

    const std::string& exact_chars = GetAllowedCharsForSyllableId(sid);
    if (exact_chars.empty()) return nullptr;

    CachedSurgicalAllow entry;
    std::unordered_map<std::string, float> char_pen;
    auto append_chars_from_sid = [](const std::string& chars_utf8, float pen, size_t max_take,
                                    std::unordered_map<std::string, float>& best_pen,
                                    std::unordered_set<std::string>* exact_out) {
      std::vector<size_t> offs = Utf8CodepointOffsets(chars_utf8);
      size_t n_ch = offs.size() > 0 ? (offs.size() - 1) : 0;
      size_t take = std::min(n_ch, max_take);
      for (size_t i = 0; i < take; ++i) {
        std::string ch = chars_utf8.substr(offs[i], offs[i + 1] - offs[i]);
        auto it = best_pen.find(ch);
        if (it == best_pen.end() || pen > it->second) best_pen[ch] = pen;
        if (exact_out) exact_out->insert(ch);
      }
    };

    append_chars_from_sid(exact_chars, 0.0f, 48, char_pen, &entry.exact_set);

    if (include_neighbors && dict_ && dict_->primary_table()) {
      constexpr float kNbrPenaltyScale = 2.6f;
      const bool is_flypy = (schema_id_ == "songyan_flypy");
      std::string syl = dict_->primary_table()->GetSyllableById(sid);
      if (!syl.empty()) {
        if (is_flypy) {
          std::string fc = CanonicalSyllableToFlypy(syl);
          if (fc.size() == 2) {
            for (size_t off = 0; off < 2; ++off) {
              for (const auto& nb : GetQwertyNeighbors(fc[off])) {
                std::string mut = fc;
                mut[off] = nb.key;
                auto fit = flypy_to_sids_.find(mut);
                if (fit == flypy_to_sids_.end()) continue;
                for (rime::SyllableId nsid : fit->second) {
                  append_chars_from_sid(GetAllowedCharsForSyllableId(nsid),
                                        -kNbrPenaltyScale * nb.dist, 24, char_pen, nullptr);
                }
              }
            }
            if (fc[0] != fc[1]) {
              std::string sw{fc[1], fc[0]};
              auto fit = flypy_to_sids_.find(sw);
              if (fit != flypy_to_sids_.end()) {
                for (rime::SyllableId nsid : fit->second) {
                  append_chars_from_sid(GetAllowedCharsForSyllableId(nsid),
                                        -kNbrPenaltyScale * 1.05f, 24, char_pen, nullptr);
                }
              }
            }
          }
        } else {
          for (size_t off = 0; off < syl.size(); ++off) {
            for (const auto& nb : GetQwertyNeighbors(syl[off])) {
              std::string mut = syl;
              mut[off] = nb.key;
              if (mut == syl) continue;
              auto sit = syl_to_id_.find(mut);
              if (sit != syl_to_id_.end()) {
                append_chars_from_sid(GetAllowedCharsForSyllableId(sit->second),
                                      -kNbrPenaltyScale * nb.dist, 24, char_pen, nullptr);
              }
            }
          }
        }
      }
    }

    entry.chars.reserve(char_pen.size() * 3);
    entry.pens.reserve(char_pen.size());
    for (const auto& kv : char_pen) {
      entry.chars.append(kv.first);
      entry.pens.push_back(kv.second);
    }
    auto [ins_it, _] = cache.emplace(sid, std::move(entry));
    return &ins_it->second;
  }

  rime::connection commit_conn_;
  rime::connection prop_conn_;
  std::unique_ptr<rime::Dictionary> dict_;
  bool dict_attempted_ = false;
  std::unordered_map<rime::SyllableId, std::string> sid_chars_cache_;
  std::unordered_map<rime::SyllableId, CachedSurgicalAllow> sid_exact_allow_cache_;
  std::unordered_map<rime::SyllableId, CachedSurgicalAllow> sid_neighbor_allow_cache_;
  std::unordered_map<std::string, rime::SyllableId> syl_to_id_;
  std::unordered_map<std::string, std::vector<rime::SyllableId>> flypy_to_sids_;
  std::unordered_map<std::string, float> flypy_logfreq_;
  bool syl_index_built_ = false;
  std::string schema_id_;
  std::string prev_input_;
  std::chrono::steady_clock::time_point last_shrink_time_{};
  uint32_t shrink_streak_ = 0;
  std::string last_tier3_input_;
  std::string last_repair_input_;
  std::vector<std::string> last_repair_texts_;
  bool schema_tier3_enabled_ = false;
  bool schema_tier3_on_demand_ = false;
  bool tier3_surgical_ = true;
  bool tier3_neighbor_patch_ = true;
  bool typo_repair_enabled_ = true;
  int tier3_beam_width_ = 4;
  int tier3_top_k_ = 4;
  int tier3_min_syllables_ = 2;
  int tier3_max_syllables_ = 32;
  double tier3_prior_offset_ = 0.0;
  double tier3_sync_margin_ = 2.5;
  double tier3_sync_min_avg_lm_ = -3.2;
  float tier3_patch_spike_thresh_ = -6.8f;
  float tier3_homophone_margin_ = 2.5f;
  float tier3_typo_margin_ = 3.0f;
  float sygr_skip_margin_ = 10.0f;
  bool initial_allow_built_ = false;
  bool initial_allow_has_grammar_ = false;
  std::string initial_allow_cache_[26];
};

// Native Rime processor mirroring librime-predict's Predictor: listens to commit/context updates
// and opens a standard `prediction` + `placeholder` segment so Songyan's own CandidateBrowser,
// paging, expanded drawer, and dismiss/select flow handle neural predictions with zero parallel UI.
class SongyanLmPredictor : public rime::Processor {
 public:
  explicit SongyanLmPredictor(const rime::Ticket& ticket) : rime::Processor(ticket) {
    MaybeAutoLoadFromSchema(ticket);
    if (ticket.schema && ticket.schema->config()) {
      bool cfg_pred = true;
      if (ticket.schema->config()->GetBool("songyan_lm/prediction", &cfg_pred)) {
        schema_prediction_enabled_ = cfg_pred;
      }
    }
    if (engine_ && engine_->context()) {
      auto* ctx = engine_->context();
      SyncInitialProperties(ctx);
      commit_conn_ = ctx->commit_notifier().connect([this](rime::Context* c) {
        OnCommitFromNotifier(c);
        pending_predict_ = true;
      });
      select_conn_ = ctx->select_notifier().connect([this](rime::Context*) {
        last_action_ = kSelect;
        ResetBackspaceStreak(state());
      });
      update_conn_ = ctx->update_notifier().connect([this](rime::Context* c) {
        OnContextUpdate(c);
      });
      prop_conn_ = ctx->property_update_notifier().connect(
          [](rime::Context* c, const std::string& prop) {
            ApplyContextProperty(c, prop, /*allow_tier3_refresh=*/false);
          });
    }
  }

  ~SongyanLmPredictor() override {
    commit_conn_.disconnect();
    select_conn_.disconnect();
    update_conn_.disconnect();
    prop_conn_.disconnect();
  }

  rime::ProcessResult ProcessKeyEvent(const rime::KeyEvent& key_event) override {
    if (!engine_) return rime::kNoop;
    if (key_event.release()) return rime::kNoop;
    const int keycode = key_event.keycode();
    auto& st = state();
    if (keycode == XK_BackSpace) {
      const auto now = std::chrono::steady_clock::now();
      const bool rapid =
          st.consecutive_backspaces > 0 &&
          std::chrono::duration_cast<std::chrono::milliseconds>(now - st.last_backspace_time)
                  .count() <= 220;
      st.consecutive_backspaces = rapid ? (st.consecutive_backspaces + 1) : 1;
      st.last_backspace_time = now;
      st.last_key_was_backspace.store(true, std::memory_order_release);
      if (!st.touch_trace.empty()) {
        st.touch_trace.pop_back();
      }

      // If deleting already-committed text immediately after a commit, track how many chars were
      // deleted so erasing the full last commit suppresses that rejected candidate on retype.
      auto* ctx = engine_->context();
      if (ctx && ctx->composition().empty() && st.last_committed_chars > 0 &&
          std::chrono::duration_cast<std::chrono::seconds>(now - st.last_commit_time).count() <=
              6) {
        ++st.deleted_committed_chars;
        if (st.deleted_committed_chars == st.last_committed_chars &&
            !st.last_committed_text.empty()) {
          st.suppressed_candidate = st.last_committed_text;
          st.suppressed_until = now + std::chrono::seconds(15);
          // Undo the recency increment for the rejected candidate.
          auto rit = st.session_phrase_counts.find(st.last_committed_text);
          if (rit != st.session_phrase_counts.end() && rit->second > 0) {
            --rit->second;
          }
        }
      }
    } else {
      ResetBackspaceStreak(st);
    }
    if (keycode == XK_BackSpace || keycode == XK_Escape) {
      if (keycode == XK_Escape) {
        st.touch_trace.clear();
      }
      last_action_ = kDelete;
      pending_predict_ = false;
      state().last_predictions.clear();
      auto* ctx = engine_->context();
      if (ctx && !ctx->composition().empty() &&
          ctx->composition().back().HasTag("prediction")) {
        ctx->Clear();
        return rime::kAccepted;
      }
    } else {
      last_action_ = kUnspecified;
    }
    return rime::kNoop;
  }

 private:
  enum Action { kUnspecified, kSelect, kDelete };

  void OnContextUpdate(rime::Context* ctx) {
    auto& st = state();
    if (self_updating_ || !pending_predict_ || !ctx || !st.session ||
        !st.enabled.load(std::memory_order_acquire) ||
        !st.prediction_enabled.load(std::memory_order_acquire) ||
        st.pending_keys.load(std::memory_order_acquire) > 0 ||
        !schema_prediction_enabled_ ||
        !ctx->composition().empty() ||
        ctx->get_option("ascii_mode") ||
        last_action_ == kDelete) {
      return;
    }
    pending_predict_ = false;
    st.last_commit_record = nullptr;
    if (ctx->commit_history().empty()) {
      return;
    }
    const auto& last_commit = ctx->commit_history().back();
    if (last_commit.text.empty() || last_commit.type == "punct" ||
        last_commit.type == "raw" || last_commit.type == "thru") {
      st.last_predictions.clear();
      return;
    }

    sylm_prediction_t raw[kPredictMaxCandidates];
    int n = sylm_predict_next(st.session, kPredictBeamWidth, kPredictMaxSteps,
                              kPredictMaxCandidates, raw);
    st.last_predictions.clear();
    if (n <= 0) return;
    st.last_predictions.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (raw[i].text[0] == '\0') continue;
      const unsigned char* p = reinterpret_cast<const unsigned char*>(raw[i].text);
      size_t len = std::strlen(raw[i].text);
      bool valid_utf8 = true;
      for (size_t j = 0; j < len;) {
        unsigned char b0 = p[j];
        if (b0 < 0x80) {
          if (b0 < 0x20 || b0 == 0x7F) { valid_utf8 = false; break; }
          j += 1;
        } else if ((b0 & 0xE0) == 0xC0) {
          if (j + 2 > len || (p[j + 1] & 0xC0) != 0x80) { valid_utf8 = false; break; }
          j += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
          if (j + 3 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80) {
            valid_utf8 = false;
            break;
          }
          if (b0 == 0xEF && p[j + 1] == 0xBF && p[j + 2] == 0xBD) { valid_utf8 = false; break; }
          j += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
          if (j + 4 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80 ||
              (p[j + 3] & 0xC0) != 0x80) {
            valid_utf8 = false;
            break;
          }
          j += 4;
        } else {
          valid_utf8 = false;
          break;
        }
      }
      if (valid_utf8) {
        st.last_predictions.emplace_back(raw[i].text, len);
      }
    }
    if (st.last_predictions.empty()) return;

    const size_t end = ctx->input().length();
    rime::Segment segment(end, end);
    segment.tags.insert("prediction");
    segment.tags.insert("placeholder");
    ctx->composition().AddSegment(segment);
    ctx->composition().back().tags.erase("raw");

    self_updating_ = true;
    ctx->update_notifier()(ctx);
    self_updating_ = false;
  }

  rime::connection commit_conn_;
  rime::connection select_conn_;
  rime::connection update_conn_;
  rime::connection prop_conn_;
  Action last_action_ = kUnspecified;
  bool pending_predict_ = false;
  bool self_updating_ = false;
  bool schema_prediction_enabled_ = true;
};

class SongyanLmPredictTranslator : public rime::Translator {
 public:
  explicit SongyanLmPredictTranslator(const rime::Ticket& ticket) : rime::Translator(ticket) {}

  rime::an<rime::Translation> Query(const std::string& /*input*/,
                                    const rime::Segment& segment) override {
    auto& st = state();
    if (!segment.HasTag("prediction") || st.last_predictions.empty() ||
        !st.enabled.load(std::memory_order_acquire)) {
      return nullptr;
    }
    auto translation = rime::New<rime::FifoTranslation>();
    const size_t end = segment.end;
    for (const auto& text : st.last_predictions) {
      translation->Append(rime::New<rime::SimpleCandidate>("prediction", end, end, text));
    }
    return translation;
  }
};

// Default per-edge penalty baked into sygr_query() (must stay aligned with sygr_engine.cc).
constexpr double kDefaultSygrEdgePenalty = -4.0;

// Unified Grammar dispatcher enforcing strict mutual exclusion between Songyan Grammar (.sygr)
// and librime-octagram (.gram):
//   - If `songyan_grammar/model` is configured (or `grammar/language` ends with `.sygr`), runs
//     sygr_query() exclusively and NEVER instantiates octagram.
//   - Otherwise, if a standard `.gram` language is configured and octagram is registered,
//     delegates exclusively to octagram and skips .sygr.
//   - Optional `songyan_grammar/edge_penalty` (double in [-30, 0]) overrides the per-edge
//     constant beta for .sygr only (has no effect when no grammar model is loaded).
//   - Optional `songyan_grammar/no_model_edge_penalty` (double in [-30, 0]) overrides the
//     per-edge constant beta when no grammar model is loaded; if unset, falls back to
//     librime::Grammar::Evaluate's neutral penalty (-13.815510557964274).
class SongyanGrammarComponent : public rime::Grammar {
 public:
  explicit SongyanGrammarComponent(rime::Config* config) {
    auto& st = state();
    std::string sygr_model;
    std::string octagram_lang;
    if (config) {
      double ep = 0.0;
      if (config->GetDouble("songyan_grammar/edge_penalty", &ep) &&
          std::isfinite(ep) && ep <= 0.0 && ep >= -30.0) {
        has_edge_penalty_ = true;
        edge_penalty_ = ep;
      }
      double nm_ep = 0.0;
      if (config->GetDouble("songyan_grammar/no_model_edge_penalty", &nm_ep) &&
          std::isfinite(nm_ep) && nm_ep <= 0.0 && nm_ep >= -30.0) {
        has_no_model_edge_penalty_ = true;
        no_model_edge_penalty_ = nm_ep;
      }
      config->GetString("songyan_grammar/model", &sygr_model);
      config->GetString("grammar/language", &octagram_lang);
      if (sygr_model.empty() && octagram_lang.size() > 5 &&
          octagram_lang.compare(octagram_lang.size() - 5, 5, ".sygr") == 0) {
        sygr_model = octagram_lang;
        octagram_lang.clear();
      }
    }

    if (!sygr_model.empty()) {
      use_sygr_ = true;
      if (!st.grammar) {
        std::filesystem::path p(sygr_model);
        if (!p.is_absolute()) {
          auto& deployer = rime::Service::instance().deployer();
          std::filesystem::path user_p = deployer.user_data_dir / p;
          p = std::filesystem::exists(user_p) ? user_p : (deployer.shared_data_dir / p);
        }
        if (std::filesystem::exists(p)) {
          sylm_rime_load_grammar(p.string().c_str());
        }
      }
      return;
    }

    // Standard .gram configured -> delegate exclusively to octagram (mutual exclusion).
    if (!octagram_lang.empty()) {
#ifdef RB_WITH_GRAMMAR
      if (!st.octagram_factory) {
        st.octagram_factory = std::make_unique<rime::OctagramComponent>();
      }
      octagram_delegate_.reset(st.octagram_factory->Create(config));
      use_sygr_ = false;
      return;
#endif
    }

    // Neither songyan_grammar/model nor grammar/language is configured: leave grammar off
    // even if another input method left a .sygr model loaded in process state.
    use_sygr_ = false;
  }

  double Query(const std::string& context, const std::string& word, bool is_rear) override {
    if (octagram_delegate_) {
      return octagram_delegate_->Query(context, word, is_rear);
    }
    auto& st = state();
    if (use_sygr_ && st.grammar) {
      double base = sygr_query(st.grammar, context.c_str(), word.c_str(), is_rear ? 1 : 0);
      return has_edge_penalty_ ? (base - kDefaultSygrEdgePenalty + edge_penalty_) : base;
    }
    // When no grammar model is active, honor only an explicit no_model_edge_penalty;
    // otherwise match librime::Grammar::Evaluate's neutral penalty (-13.815510557964274).
    return has_no_model_edge_penalty_ ? no_model_edge_penalty_ : -13.815510557964274;
  }

 private:
  std::unique_ptr<rime::Grammar> octagram_delegate_;
  bool use_sygr_ = false;
  bool has_edge_penalty_ = false;
  double edge_penalty_ = kDefaultSygrEdgePenalty;
  bool has_no_model_edge_penalty_ = false;
  double no_model_edge_penalty_ = -13.815510557964274;
};

void RegisterComponents() {
  auto& r = rime::Registry::instance();
  if (!r.Find("songyan_lm_filter")) {
    r.Register("songyan_lm_filter", new rime::Component<SongyanLmFilter>);
  }
  if (!r.Find("songyan_lm_predictor")) {
    r.Register("songyan_lm_predictor", new rime::Component<SongyanLmPredictor>);
  }
  if (!r.Find("songyan_lm_predict_translator")) {
    r.Register("songyan_lm_predict_translator",
               new rime::Component<SongyanLmPredictTranslator>);
  }
  if (!r.Find("songyan_grammar")) {
    r.Register("songyan_grammar", new rime::Component<SongyanGrammarComponent>);
  }
  // Register unified Grammar dispatcher (delegates to rime::Octagram when a .gram language
  // is configured, or runs .sygr exclusively when a .sygr model is active).
  r.Register("grammar", new rime::Component<SongyanGrammarComponent>);
}

}  // namespace

static void rime_songyan_lm_initialize() {
  RegisterComponents();
}

static void rime_songyan_lm_finalize() {
  sylm_rime_unload_model();
  sylm_rime_unload_grammar();
}

RIME_REGISTER_MODULE(songyan_lm)

extern "C" {

SYLM_API void sylm_rime_register_module(void) {
  rime_require_module_songyan_lm();
  RegisterComponents();
}

SYLM_API int sylm_rime_load_model(const char* sylm_path) {
  sylm_rime_unload_model();
  if (!sylm_path || sylm_path[0] == '\0') return -1;
  sylm_model_t* m = sylm_model_load_mmap(sylm_path);
  if (!m) return -2;
  sylm_session_t* s = sylm_session_create(m);
  if (!s) {
    sylm_model_free(m);
    return -3;
  }
  state().model = m;
  state().session = s;
  return 0;
}

SYLM_API void sylm_rime_unload_model(void) {
  auto& st = state();
  st.last_predictions.clear();
  st.context_utf8.clear();
  st.last_commit_record = nullptr;
  ClearSessionPersonalization(st);
  if (st.session) {
    sylm_session_free(st.session);
    st.session = nullptr;
  }
  if (st.model) {
    sylm_model_free(st.model);
    st.model = nullptr;
  }
}

SYLM_API int sylm_rime_is_loaded(void) {
  return (state().model != nullptr && state().session != nullptr) ? 1 : 0;
}

SYLM_API void sylm_rime_set_enabled(int enabled) {
  state().enabled.store(enabled != 0, std::memory_order_release);
  if (!enabled) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
    state().last_predictions.clear();
    state().context_utf8.clear();
    ClearSessionPersonalization(state());
  }
}

SYLM_API void sylm_rime_set_prediction_enabled(int enabled) {
  state().prediction_enabled.store(enabled != 0, std::memory_order_release);
  if (!enabled) {
    state().last_predictions.clear();
  }
}

SYLM_API void sylm_rime_set_tier3_enabled(int enabled) {
  int mode = (enabled < 0) ? -1 : (enabled != 0 ? 1 : 0);
  state().tier3_mode.store(mode, std::memory_order_release);
  if (mode == 0) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
  }
}

SYLM_API void sylm_rime_set_tier3_on_demand(int on_demand) {
  int mode = (on_demand < 0) ? -1 : (on_demand != 0 ? 1 : 0);
  state().tier3_on_demand_mode.store(mode, std::memory_order_release);
  state().tier3_trigger_armed.store(false, std::memory_order_release);
}

SYLM_API void sylm_rime_trigger_tier3_once(void) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire) ||
      st.pending_keys.load(std::memory_order_acquire) > 0) {
    return;
  }
  st.tier3_trigger_armed.store(true, std::memory_order_release);
}

SYLM_API void sylm_rime_set_pending_keys(int pending_keys) {
  state().pending_keys.store(pending_keys, std::memory_order_release);
  if (pending_keys > 0) {
    state().tier3_trigger_armed.store(false, std::memory_order_release);
  }
}

SYLM_API int sylm_rime_set_context(const char* utf8_before_cursor, size_t byte_len) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  std::string incoming(utf8_before_cursor ? utf8_before_cursor : "", byte_len);

  // Deduplicate and preserve sliding-window KV-cache across host echo callbacks:
  // after OnCommitFromNotifier already advanced st.context_utf8 (and transferred cand_pool KV),
  // UIKit/Android may fire a delayed context sync with a fixed-length trailing slice (e.g. 96 chars).
  // Skipping exact/suffix-identical echoes or appending only the delta avoids thrashing the cache.
  if (!incoming.empty() && !st.context_utf8.empty()) {
    if (incoming == st.context_utf8) {
      return static_cast<int>(st.context_utf8.size());
    }
    const size_t min_len = std::min(incoming.size(), st.context_utf8.size());
    if (min_len >= 48) {
      if (st.context_utf8.size() > incoming.size() &&
          st.context_utf8.compare(st.context_utf8.size() - incoming.size(), incoming.size(),
                                  incoming) == 0) {
        return static_cast<int>(st.context_utf8.size());
      }
      if (incoming.size() > st.context_utf8.size() &&
          incoming.compare(incoming.size() - st.context_utf8.size(), st.context_utf8.size(),
                           st.context_utf8) == 0) {
        return static_cast<int>(st.context_utf8.size());
      }
    }
    // Check if incoming overlaps the tail of st.context_utf8 (>= 24 bytes) with a new suffix:
    // append only the delta so sylm_session_set_context stays on the incremental KV-cache path.
    constexpr size_t kMinOverlap = 24;
    if (st.context_utf8.size() >= kMinOverlap && incoming.size() > kMinOverlap) {
      const size_t probe_len = std::min<size_t>(48, st.context_utf8.size());
      const std::string tail_probe = st.context_utf8.substr(st.context_utf8.size() - probe_len);
      size_t pos = incoming.rfind(tail_probe);
      if (pos != std::string::npos) {
        size_t delta_start = pos + probe_len;
        if (delta_start < incoming.size()) {
          st.context_utf8.append(incoming, delta_start, incoming.size() - delta_start);
          if (st.context_utf8.size() > kMaxContextBytes) {
            TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
          }
          st.last_commit_record = nullptr;
          return sylm_session_set_context(st.session, st.context_utf8.data(),
                                          st.context_utf8.size());
        }
        return static_cast<int>(st.context_utf8.size());
      }
    }
    // Backward-delete sliding-window preservation: when deleting already-committed text in a long
    // (>96-char) document shifts the host's trailing slice left by 1 char, locate incoming's tail
    // inside st.context_utf8 and truncate in place so sylm_session_set_context keeps the cached
    // prefix KV-cache (1 token step instead of a full 96-token prefill on every backspace).
    if (st.context_utf8.size() >= kMinOverlap && incoming.size() >= kMinOverlap) {
      const size_t probe_len = std::min<size_t>(48, incoming.size());
      size_t probe_start = incoming.size() - probe_len;
      while (probe_start < incoming.size() &&
             (static_cast<unsigned char>(incoming[probe_start]) & 0xC0) == 0x80) {
        ++probe_start;
      }
      if (incoming.size() - probe_start >= kMinOverlap) {
        const std::string tail_probe = incoming.substr(probe_start);
        size_t pos = st.context_utf8.rfind(tail_probe);
        if (pos != std::string::npos) {
          size_t new_end = pos + tail_probe.size();
          if (new_end >= kMinOverlap && new_end < st.context_utf8.size()) {
            st.context_utf8.resize(new_end);
            st.last_commit_record = nullptr;
            return sylm_session_set_context(st.session, st.context_utf8.data(),
                                            st.context_utf8.size());
          }
        }
      }
    }
  }

  st.context_utf8 = std::move(incoming);
  if (st.context_utf8.size() > kMaxContextBytes) {
    TrimUtf8Prefix(st.context_utf8, kTrimContextBytes);
  }
  st.last_commit_record = nullptr;
  return sylm_session_set_context(st.session, st.context_utf8.data(), st.context_utf8.size());
}

SYLM_API void sylm_rime_trim_memory(void) {
  state().last_predictions.clear();
  state().context_utf8.clear();
  state().last_commit_record = nullptr;
  ClearSessionPersonalization(state());
  if (state().session) {
    sylm_session_trim_memory(state().session);
  }
}

SYLM_API int sylm_rime_predict_next(int beam_width, int max_steps, int top_k,
                                    sylm_prediction_t* out_preds) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  return sylm_predict_next(st.session, beam_width, max_steps, top_k, out_preds);
}

SYLM_API int sylm_rime_complete_prefix(const char* prefix_utf8, size_t prefix_len, int max_steps,
                                       int top_k, sylm_prediction_t* out_preds) {
  auto& st = state();
  if (!st.session || !st.enabled.load(std::memory_order_acquire)) return 0;
  return sylm_complete_prefix(st.session, prefix_utf8, prefix_len, max_steps, top_k, out_preds);
}

SYLM_API int sylm_rime_load_grammar(const char* sygr_path) {
  sylm_rime_unload_grammar();
  if (!sygr_path || sygr_path[0] == '\0') return -1;
  SygrModel* g = sygr_model_load_mmap(sygr_path);
  if (!g) return -2;
  state().grammar = g;
  return 0;
}

SYLM_API void sylm_rime_unload_grammar(void) {
  auto& st = state();
  if (st.grammar) {
    sygr_model_free(st.grammar);
    st.grammar = nullptr;
  }
}

}  // extern "C"
