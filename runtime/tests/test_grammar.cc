#include "songyan_grammar.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Reference implementation matching the original .sygr binary format and forward-decoding
// semantics, used to verify exact bit-for-bit floating-point equivalence.
constexpr uint32_t kSygrMagic = 0x52475953u;
constexpr uint32_t kSygrVersion = 1u;
constexpr uint32_t kMaxOrder = 4u;
constexpr uint32_t kBucketBits = 16u;
constexpr uint32_t kNumBuckets = 1u << kBucketBits;
constexpr float kScoreScale = 1000.0f;
constexpr uint32_t kClauseStartCp = static_cast<uint32_t>('^');
constexpr double kEdgeBasePenalty = -4.0;

#pragma pack(push, 1)
struct SygrHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t max_order;
  uint32_t flags;
  float default_unigram_lp;
  float rear_penalty;
  uint64_t counts[4];
  uint64_t typo_count;
  uint64_t table_offsets[5];
};

struct EntryWithBackoff {
  uint64_t hash;
  int16_t logp_q;
  int16_t backoff_q;
};

struct EntryLeaf {
  uint64_t hash;
  int16_t val_q;
};
#pragma pack(pop)

uint64_t ref_hash_bytes(const uint8_t* data, size_t len) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

uint64_t ref_hash_cps(const uint32_t* cps, size_t n) {
  return ref_hash_bytes(reinterpret_cast<const uint8_t*>(cps), n * sizeof(uint32_t));
}

void ref_utf8_to_codepoints(const char* s, std::vector<uint32_t>& out) {
  if (!s) return;
  const auto* p = reinterpret_cast<const uint8_t*>(s);
  while (*p) {
    uint32_t cp = 0;
    if (*p < 0x80) {
      cp = *p++;
    } else if ((*p & 0xE0) == 0xC0 && p[1]) {
      cp = ((*p & 0x1F) << 6) | (p[1] & 0x3F);
      p += 2;
    } else if ((*p & 0xF0) == 0xE0 && p[1] && p[2]) {
      cp = ((*p & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F);
      p += 3;
    } else if ((*p & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
      cp = ((*p & 0x07) << 18) | ((p[1] & 0x3F) << 12) | ((p[2] & 0x3F) << 6) | (p[3] & 0x3F);
      p += 4;
    } else {
      ++p;
      continue;
    }
    out.push_back(cp);
  }
}

bool ref_is_clause_punct(uint32_t cp) {
  switch (cp) {
    case 0xFF0C:
    case 0x3002:
    case 0xFF01:
    case 0xFF1F:
    case 0xFF1B:
    case 0xFF1A:
    case 0x3001:
    case ',':
    case '.':
    case '!':
    case '?':
    case ';':
    case ':':
    case '\n':
    case '\r':
    case '\t':
      return true;
    default:
      return false;
  }
}

struct SyntheticModelData {
  float default_unigram_lp = -12.5f;
  float rear_penalty = -0.75f;
  std::vector<EntryWithBackoff> orders[3];
  std::vector<EntryLeaf> order4;
  std::vector<EntryLeaf> typos;

  void add_ngram(const std::string& utf8, int16_t logp_q, int16_t backoff_q) {
    std::vector<uint32_t> cps;
    ref_utf8_to_codepoints(utf8.c_str(), cps);
    assert(!cps.empty() && cps.size() <= 4);
    const uint64_t h = ref_hash_cps(cps.data(), cps.size());
    if (cps.size() == 4) {
      order4.push_back(EntryLeaf{h, logp_q});
    } else {
      orders[cps.size() - 1].push_back(EntryWithBackoff{h, logp_q, backoff_q});
    }
  }

  void add_typo(const std::string& utf8, int16_t val_q) {
    std::vector<uint32_t> cps;
    ref_utf8_to_codepoints(utf8.c_str(), cps);
    assert(cps.size() >= 2 && cps.size() <= 4);
    typos.push_back(EntryLeaf{ref_hash_cps(cps.data(), cps.size()), val_q});
  }

  void finalize_tables() {
    auto cmp_bo = [](const EntryWithBackoff& a, const EntryWithBackoff& b) {
      return a.hash < b.hash;
    };
    auto cmp_leaf = [](const EntryLeaf& a, const EntryLeaf& b) {
      return a.hash < b.hash;
    };
    for (int i = 0; i < 3; ++i) {
      std::sort(orders[i].begin(), orders[i].end(), cmp_bo);
      orders[i].erase(
          std::unique(orders[i].begin(), orders[i].end(),
                      [](const EntryWithBackoff& a, const EntryWithBackoff& b) {
                        return a.hash == b.hash;
                      }),
          orders[i].end());
    }
    std::sort(order4.begin(), order4.end(), cmp_leaf);
    order4.erase(std::unique(order4.begin(), order4.end(),
                             [](const EntryLeaf& a, const EntryLeaf& b) {
                               return a.hash == b.hash;
                             }),
                 order4.end());
    std::sort(typos.begin(), typos.end(), cmp_leaf);
    typos.erase(std::unique(typos.begin(), typos.end(),
                            [](const EntryLeaf& a, const EntryLeaf& b) {
                              return a.hash == b.hash;
                            }),
                typos.end());
  }

  template <typename EntryT>
  static const EntryT* find_entry(const std::vector<EntryT>& vec, uint64_t h) {
    auto it = std::lower_bound(vec.begin(), vec.end(), h,
                               [](const EntryT& e, uint64_t val) { return e.hash < val; });
    if (it != vec.end() && it->hash == h) return &(*it);
    return nullptr;
  }

  float ref_mkn_char_logp(const uint32_t* seq, size_t pos) const {
    const size_t max_ctx = std::min<size_t>(pos, kMaxOrder - 1);
    float accum_bo = 0.0f;
    for (int ctx_len = static_cast<int>(max_ctx); ctx_len >= 0; --ctx_len) {
      const size_t start = pos - static_cast<size_t>(ctx_len);
      const size_t n = static_cast<size_t>(ctx_len) + 1;
      const uint64_t h = ref_hash_cps(seq + start, n);
      if (n == 4) {
        if (const auto* e = find_entry(order4, h)) {
          return accum_bo + static_cast<float>(e->val_q) / kScoreScale;
        }
      } else {
        if (const auto* e = find_entry(orders[n - 1], h)) {
          return accum_bo + static_cast<float>(e->logp_q) / kScoreScale;
        }
      }
      if (ctx_len > 0) {
        const uint64_t h_ctx = ref_hash_cps(seq + start, static_cast<size_t>(ctx_len));
        if (const auto* ce = find_entry(orders[ctx_len - 1], h_ctx)) {
          accum_bo += static_cast<float>(ce->backoff_q) / kScoreScale;
        }
      }
    }
    return accum_bo + default_unigram_lp;
  }

  double ref_query(const char* context, const char* word, int is_rear) const {
    if (!word || !*word) return 0.0;
    std::vector<uint32_t> seq;
    if (context && *context) {
      std::vector<uint32_t> ctx_cps;
      ref_utf8_to_codepoints(context, ctx_cps);
      size_t start = ctx_cps.size();
      bool hit_punct = false;
      while (start > 0 && (ctx_cps.size() - start) < 4) {
        if (ref_is_clause_punct(ctx_cps[start - 1])) {
          hit_punct = true;
          break;
        }
        --start;
      }
      if (hit_punct || start == 0) {
        seq.push_back(kClauseStartCp);
      }
      seq.insert(seq.end(), ctx_cps.begin() + static_cast<ptrdiff_t>(start), ctx_cps.end());
    } else {
      seq.push_back(kClauseStartCp);
    }
    const size_t ctx_len = seq.size();
    ref_utf8_to_codepoints(word, seq);
    const size_t total_len = seq.size();
    if (total_len == ctx_len) return 0.0;

    double sum_logp = 0.0;
    for (size_t pos = ctx_len; pos < total_len; ++pos) {
      sum_logp += static_cast<double>(ref_mkn_char_logp(seq.data(), pos));
    }
    double score = kEdgeBasePenalty + sum_logp;

    if (!typos.empty()) {
      for (size_t span = 2; span <= 4; ++span) {
        if (total_len < span) break;
        const size_t start_min = (ctx_len + 1 >= span) ? (ctx_len + 1 - span) : 0;
        const size_t start_max = total_len - span;
        for (size_t st = start_min; st <= start_max; ++st) {
          const uint64_t h = ref_hash_cps(seq.data() + st, span);
          if (const auto* te = find_entry(typos, h)) {
            score += static_cast<double>(te->val_q) / kScoreScale;
          }
        }
      }
    }

    if (is_rear && rear_penalty != 0.0f) {
      score += static_cast<double>(rear_penalty);
    }
    return score;
  }

  template <typename EntryT>
  static void write_bucketed_table(std::ofstream& out, const std::vector<EntryT>& entries) {
    if (entries.empty()) return;
    std::vector<uint32_t> buckets(kNumBuckets + 1, 0);
    for (const auto& e : entries) {
      const uint32_t b = static_cast<uint32_t>(e.hash >> (64 - kBucketBits));
      ++buckets[b + 1];
    }
    for (uint32_t i = 1; i <= kNumBuckets; ++i) {
      buckets[i] += buckets[i - 1];
    }
    out.write(reinterpret_cast<const char*>(buckets.data()),
              static_cast<std::streamsize>(buckets.size() * sizeof(uint32_t)));
    out.write(reinterpret_cast<const char*>(entries.data()),
              static_cast<std::streamsize>(entries.size() * sizeof(EntryT)));
  }

  bool write_to_file(const std::filesystem::path& path) {
    finalize_tables();
    SygrHeader hdr{};
    hdr.magic = kSygrMagic;
    hdr.version = kSygrVersion;
    hdr.max_order = kMaxOrder;
    hdr.flags = 0;
    hdr.default_unigram_lp = default_unigram_lp;
    hdr.rear_penalty = rear_penalty;
    for (int i = 0; i < 3; ++i) hdr.counts[i] = orders[i].size();
    hdr.counts[3] = order4.size();
    hdr.typo_count = typos.size();

    constexpr uint64_t kBucketBytes = (kNumBuckets + 1) * sizeof(uint32_t);
    uint64_t offset = sizeof(SygrHeader);
    for (int i = 0; i < 3; ++i) {
      if (!orders[i].empty()) {
        hdr.table_offsets[i] = offset;
        offset += kBucketBytes + orders[i].size() * sizeof(EntryWithBackoff);
      }
    }
    if (!order4.empty()) {
      hdr.table_offsets[3] = offset;
      offset += kBucketBytes + order4.size() * sizeof(EntryLeaf);
    }
    if (!typos.empty()) {
      hdr.table_offsets[4] = offset;
      offset += kBucketBytes + typos.size() * sizeof(EntryLeaf);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    for (int i = 0; i < 3; ++i) write_bucketed_table(out, orders[i]);
    write_bucketed_table(out, order4);
    write_bucketed_table(out, typos);
    return out.good();
  }
};

SyntheticModelData build_synthetic_model() {
  SyntheticModelData d;
  // Unigrams with distinct logp and backoff weights
  d.add_ngram("^", -1100, -310);
  d.add_ngram("我", -2100, -420);
  d.add_ngram("觉", -3300, -510);
  d.add_ngram("得", -2500, -390);
  d.add_ngram("决", -4100, -620);
  d.add_ngram("今", -2900, -450);
  d.add_ngram("天", -2600, -410);
  d.add_ngram("气", -3100, -480);
  d.add_ngram("真", -3000, -430);
  d.add_ngram("不", -2200, -370);
  d.add_ngram("错", -3400, -500);
  d.add_ngram("露", -3800, -550);
  d.add_ngram("营", -3900, -560);
  d.add_ngram("一", -1800, -330);
  d.add_ngram("二", -2300, -360);
  d.add_ngram("三", -2400, -380);
  d.add_ngram("四", -2700, -400);
  d.add_ngram("五", -2800, -420);
  d.add_ngram("A", -1500, -250);
  d.add_ngram("B", -1600, -260);
  d.add_ngram("C", -1700, -270);
  d.add_ngram("D", -1800, -280);
  d.add_ngram("é", -2000, -310);
  d.add_ngram("😀", -2600, -440);

  // Bigrams (including clause-start '^' transitions to detect any prepending bugs)
  d.add_ngram("^我", -1400, -280);
  d.add_ngram("^露", -2400, -350);
  d.add_ngram("^A", -1200, -210);
  d.add_ngram("^一", -1300, -220);
  d.add_ngram("我觉", -1200, -240);
  d.add_ngram("觉得", -900, -190);
  d.add_ngram("今天", -1100, -230);
  d.add_ngram("天天", -1800, -290);
  d.add_ngram("天气", -950, -180);
  d.add_ngram("露营", -850, -170);
  d.add_ngram("不错", -1050, -200);
  d.add_ngram("三四", -1350, -250);
  d.add_ngram("四五", -1450, -260);
  d.add_ngram("AB", -1150, -205);
  d.add_ngram("CD", -1250, -215);
  d.add_ngram("é😀", -1750, -305);

  // Trigrams (with non-zero backoff so 4-gram miss -> 3-gram backoff is exercised)
  d.add_ngram("^我觉", -950, -160);
  d.add_ngram("^一二", -1050, -195);
  d.add_ngram("^AB", -1000, -185);
  d.add_ngram("我觉得", -650, -120);
  d.add_ngram("今天天", -880, -175);
  d.add_ngram("天天气", -790, -155);
  d.add_ngram("二三四", -1120, -210);
  d.add_ngram("三四五", -1180, -225);
  d.add_ngram("真不错", -820, -165);
  d.add_ngram("去露营", -770, -145);
  d.add_ngram("ABC", -980, -190);
  d.add_ngram("BCD", -1020, -195);

  // 4-grams (including '^' + 3-char context so 4-char vs 5-char boundary differs!)
  d.add_ngram("^一二三", -700, 0);
  d.add_ngram("^ABC", -720, 0);
  d.add_ngram("一二三四", -740, 0);
  d.add_ngram("二三四五", -760, 0);
  d.add_ngram("今天天气", -620, 0);
  d.add_ngram("ABCD", -680, 0);
  d.add_ngram("三四露营", -810, 0);

  // Typo penalties (spans 2, 3, 4)
  d.add_typo("决得", -3200);
  d.add_typo("我决得", -1800);
  d.add_typo("四五决得", -1400);

  return d;
}

std::string repeat_str(const std::string& unit, size_t count) {
  std::string out;
  out.reserve(unit.size() * count);
  for (size_t i = 0; i < count; ++i) out += unit;
  return out;
}

double measure_median_ms_per_10k(const SygrModel* m, const char* ctx, const char* word) {
  constexpr int kQueriesPerTrial = 10000;
  constexpr int kTrials = 9;
  volatile double sink = 0.0;
  // Warmup
  for (int i = 0; i < 1000; ++i) {
    sink += sygr_query(m, ctx, word, 0);
  }
  std::vector<double> samples;
  samples.reserve(kTrials);
  for (int t = 0; t < kTrials; ++t) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kQueriesPerTrial; ++i) {
      sink += sygr_query(m, ctx, word, 0);
    }
    const auto t1 = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  (void)sink;
  return samples[samples.size() / 2];
}

void run_scaling_check(const SygrModel* m) {
  const std::string tail = "打算去";
  const std::string ctx16 = repeat_str("今", 13) + tail;
  const std::string ctx128 = repeat_str("今", 125) + tail;
  const std::string ctx256 = repeat_str("今", 253) + tail;

  // Tail-identical contexts of lengths 16, 128, 256 must produce exact same score.
  const double s16 = sygr_query(m, ctx16.c_str(), "露营", 0);
  const double s128 = sygr_query(m, ctx128.c_str(), "露营", 0);
  const double s256 = sygr_query(m, ctx256.c_str(), "露营", 0);
  assert(s16 == s128);
  assert(s16 == s256);

  const double ms16 = measure_median_ms_per_10k(m, ctx16.c_str(), "露营");
  const double ms128 = measure_median_ms_per_10k(m, ctx128.c_str(), "露营");
  const double ms256 = measure_median_ms_per_10k(m, ctx256.c_str(), "露营");
  const double ratio = ms256 / std::max(ms16, 1e-6);
  std::printf("[scaling] 16ch=%.3f ms/10k | 128ch=%.3f ms/10k | 256ch=%.3f ms/10k | 256/16=%.2fx\n",
              ms16, ms128, ms256, ratio);
  std::fflush(stdout);
  assert(ratio < 2.0 && "sygr_query latency should stay flat between 16 and 256 chars");
}

void run_self_test() {
  SyntheticModelData ref = build_synthetic_model();
  const auto tmp_path =
      std::filesystem::temp_directory_path() / "songyan_test_grammar_synth.sygr";
  assert(ref.write_to_file(tmp_path));

  SygrModel* m = sygr_model_load_mmap(tmp_path.string().c_str());
  assert(m != nullptr && "Failed to load synthetic .sygr");

  struct Case {
    const char* name;
    std::string ctx;
    bool null_ctx;
    std::string word;
    int is_rear;
  };

  const std::string long128_cjk = repeat_str("今", 124) + "一二三四";
  const std::string long256_cjk = repeat_str("天", 252) + "一二三四";
  const std::string long128_punct = repeat_str("今", 124) + "，一二三";
  const std::string long256_punct = repeat_str("今", 250) + "。一二三四";
  const std::string long256_mixed = repeat_str("Aé中😀", 63) + "é😀CD";

  const std::vector<Case> cases = {
      // Empty / null contexts
      {"null_ctx", "", true, "露营", 0},
      {"empty_ctx", "", false, "露营", 0},
      {"empty_ctx_rear", "", false, "觉得", 1},

      // Short contexts (1..4 chars -> prepend kClauseStartCp)
      {"short_1ch", "我", false, "觉得", 0},
      {"short_2ch", "一二", false, "三四", 0},
      {"short_3ch", "一二三", false, "四", 0},
      {"boundary_4ch_no_punct", "一二三四", false, "露营", 0},
      {"boundary_5ch_no_punct", "五一二三四", false, "露营", 0},
      {"boundary_4ch_ascii", "ABCD", false, "A", 0},
      {"boundary_5ch_ascii", "XABCD", false, "A", 0},

      // Punctuated contexts
      {"trailing_cjk_comma", "你好，", false, "露营", 0},
      {"trailing_ascii_period", "hello.", false, "A", 0},
      {"punct_plus_1ch", "前面！我", false, "觉得", 0},
      {"punct_plus_2ch", "前面；一二", false, "三四", 0},
      {"punct_plus_3ch", "前面？一二三", false, "四", 0},
      {"punct_plus_4ch", "，一二三四", false, "露营", 0},
      {"newline_punct", "line1\nAB", false, "CD", 0},
      {"tab_punct", "col1\tABC", false, "D", 0},

      // Long contexts (128 and 256 chars)
      {"long_128_cjk", long128_cjk, false, "露营", 0},
      {"long_256_cjk", long256_cjk, false, "露营", 0},
      {"long_128_punct", long128_punct, false, "四", 0},
      {"long_256_punct", long256_punct, false, "露营", 0},
      {"long_256_mixed_utf8", long256_mixed, false, "AB", 1},

      // Multi-byte UTF-8 (1, 2, 3, 4 bytes)
      {"multibyte_2_4", "é😀", false, "CD", 0},
      {"multibyte_4ch", "Aé中😀", false, "A", 0},
      {"multibyte_5ch", "BAé中😀", false, "A", 0},

      // Typos and backoff chains (4-gram -> 3-gram -> 2-gram -> 1-gram -> OOV)
      {"typo_2_3", "我", false, "决得", 0},
      {"typo_4", "一二三四五", false, "决得", 0},
      {"oov_word", "今天天气", false, "未知词", 0},
      {"backoff_chain", "今天", false, "天气", 0},

      // Malformed UTF-8 contexts (must fall back and match forward decoder bit-for-bit)
      {"malformed_lone_cont", "\x80\x81", false, "露营", 0},
      {"malformed_prefix_cont_4ascii", "\x80" "ABCD", false, "A", 0},
      {"malformed_prefix_ff_4ascii", "\xFF\xFF" "ABCD", false, "A", 0},
      {"malformed_mid_cont", "你好\x80世界", false, "露营", 0},
      {"malformed_trunc_2b", "今天\xC2", false, "天气", 0},
      {"malformed_trunc_3b", "今天\xE4\xB8", false, "天气", 0},
      {"malformed_trunc_4b", "今天\xF0\x9F\x98", false, "天气", 0},
      {"malformed_lead2_ascii", "我\xC2" "A", false, "B", 0},
      {"malformed_lead3_ascii", "我\xE4" "AB", false, "C", 0},
      {"malformed_lead4_ascii", "我\xF0" "ABC", false, "D", 0},
      {"malformed_lead4_5ascii", "\xF0" "ABCDE", false, "A", 0},
      {"malformed_lead3_punct", "\xE4" "AB,CD", false, "A", 0},
      {"malformed_only_ff", "\xFF\xFE", false, "露营", 0},
      {"malformed_long_prefix_valid_tail", "\xFF" + repeat_str("今", 128) + "一二三四", false, "露营", 0},
      {"malformed_valid_prefix_bad_tail", repeat_str("今", 128) + "一二\xE4\xB8", false, "露营", 0},
  };

  for (const auto& c : cases) {
    const char* ctx_ptr = c.null_ctx ? nullptr : c.ctx.c_str();
    const double actual = sygr_query(m, ctx_ptr, c.word.c_str(), c.is_rear);
    const double expected = ref.ref_query(ctx_ptr, c.word.c_str(), c.is_rear);
    if (actual != expected) {
      std::fprintf(stderr, "[FAIL] case '%s': actual=%.17g expected=%.17g\n",
                   c.name, actual, expected);
      assert(actual == expected);
    }
  }

  // Verify the 4-char vs 5-char boundary explicitly changes the score when '^' is in the model
  const double s_4ch = sygr_query(m, "ABC", "D", 0);
  const double s_5ch = sygr_query(m, "XXABC", "D", 0);
  assert(s_4ch == ref.ref_query("ABC", "D", 0));
  assert(s_5ch == ref.ref_query("XXABC", "D", 0));

  // Verify 4-char context without punct prepends '^' while 5-char does not (using '^一二三' vs '一二三')
  const double s_b4 = sygr_query(m, "一二", "三", 0);
  const double s_b5 = sygr_query(m, "五四一二", "三", 0);
  assert(s_b4 != s_b5);
  assert(s_b4 == ref.ref_query("一二", "三", 0));
  assert(s_b5 == ref.ref_query("五四一二", "三", 0));

  std::printf("[self-test] %zu exact floating-point equivalence cases PASS\n", cases.size());

  run_scaling_check(m);

  sygr_model_free(m);
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
    run_self_test();
    return 0;
  }
  if (argc < 2) {
    std::cerr << "Usage: test_grammar <path/to/model.sygr> | --self-test\n";
    return 1;
  }

  const auto t0 = std::chrono::steady_clock::now();
  SygrModel* m = sygr_model_load_mmap(argv[1]);
  assert(m != nullptr && "Failed to load .sygr");
  const auto t1 = std::chrono::steady_clock::now();

  SygrStats st{};
  sygr_model_stats(m, &st);
  std::printf("[test_grammar] loaded v%u (order=%u, %.2f MB) in %.3f ms | "
              "1g=%llu 2g=%llu 3g=%llu 4g=%llu typos=%llu\n",
              st.version, st.max_order, st.file_bytes / 1048576.0,
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              static_cast<unsigned long long>(st.counts[0]),
              static_cast<unsigned long long>(st.counts[1]),
              static_cast<unsigned long long>(st.counts[2]),
              static_cast<unsigned long long>(st.counts[3]),
              static_cast<unsigned long long>(st.typo_count));

  // 1. Everyday preference: correct phrase beats homophone typo
  const double s_good = sygr_query(m, "我", "觉得", 0);
  const double s_bad = sygr_query(m, "我", "决得", 0);
  std::printf("  '我觉得'=%.3f vs '我决得'=%.3f\n", s_good, s_bad);
  assert(s_good > s_bad);

  // 2. Non-diluted multi-char LM margin: full 2-char sum_logp preserves strong preference
  // for 洗了 over 吸了 after 早上 (v1 divided by word_chars and halved the margin).
  const double s_wash = sygr_query(m, "早上", "洗了", 0);
  const double s_suck = sygr_query(m, "早上", "吸了", 0);
  std::printf("  '早上+洗了'=%.3f vs '早上+吸了'=%.3f (delta=%.3f)\n",
              s_wash, s_suck, s_wash - s_suck);
  assert(s_wash - s_suck > 2.5);

  // 3. Chain-rule additivity across segmentation boundaries (excluding kEdgeBasePenalty):
  // scoring a 2-char word equals the sum of its two character transitions.
  const double s_ab = sygr_query(m, "今天", "天气", 0) - kEdgeBasePenalty;
  const double s_a = sygr_query(m, "今天", "天", 0) - kEdgeBasePenalty;
  const double s_b = sygr_query(m, "今天天", "气", 0) - kEdgeBasePenalty;
  std::printf("  chain-rule check: '今天+天气'=%.4f vs '天'+'气'=%.4f\n", s_ab, s_a + s_b);
  assert(std::fabs(s_ab - (s_a + s_b)) < 1e-6);

  // 4. Tail equivalence & flat latency scaling across 16, 128, and 256 char contexts
  run_scaling_check(m);

  // 5. Throughput benchmark (100k queries)
  constexpr int kIters = 100000;
  const auto b0 = std::chrono::steady_clock::now();
  volatile double sink = 0.0;
  for (int i = 0; i < kIters; ++i) {
    sink += sygr_query(m, "今天天气真不错，周末打算去", "露营", 0);
  }
  const auto b1 = std::chrono::steady_clock::now();
  const double us_per_q =
      std::chrono::duration<double, std::micro>(b1 - b0).count() / kIters;
  std::printf("[test_grammar] PASS | %.3f us/query (%.2fM queries/sec)\n",
              us_per_q, 1.0 / us_per_q);

  sygr_model_free(m);
  return 0;
}
