#include "songyan_lm.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model.sylm>\n", argv[0]);
    return 1;
  }
  auto t_load0 = std::chrono::steady_clock::now();
  sylm_model_t* model = sylm_model_load_mmap(argv[1]);
  auto t_load1 = std::chrono::steady_clock::now();
  if (!model) {
    std::fprintf(stderr, "Failed to load %s\n", argv[1]);
    return 2;
  }
  double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
  std::printf("[ok] mmap loaded in %.3f ms\n", load_ms);

  sylm_session_t* sess = sylm_session_create(model);
  const char* ctx = "服务器跑了一晚上突然崩溃了，排查发现是";
  int n_ctx = sylm_session_set_context(sess, ctx, std::strlen(ctx));
  std::printf("[ok] context tokens: %d\n", n_ctx);

  const char* cands[] = {"内存写漏", "内存泄漏", "内村泄漏", "内存鞋楼"};
  float scores[4] = {};
  sylm_score_candidates(sess, cands, 4, scores, 0);

  // Benchmark Cold vs Warm Rerank (16 candidates)
  const char* cands16[16] = {
      "内存写漏", "内存泄漏", "内村泄漏", "内存鞋楼",
      "内存溢出", "内存占用", "内存不足", "内存告警",
      "系统崩溃", "服务挂了", "进程重启", "接口超时",
      "线程死锁", "磁盘满了", "网络异常", "配置错误",
  };
  float scores16_cold[16] = {};
  float scores16_warm[16] = {};
  constexpr int kColdRuns = 5;
  double cold_total_ms = 0.0;
  for (int r = 0; r < kColdRuns; ++r) {
    sylm_session_trim_memory(sess);
    sylm_session_set_context(sess, ctx, std::strlen(ctx));
    auto t0 = std::chrono::steady_clock::now();
    sylm_score_candidates(sess, cands16, 16, scores16_cold, 0);
    auto t1 = std::chrono::steady_clock::now();
    cold_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  double cold_ms = cold_total_ms / kColdRuns;

  // Warm repeat (100% candidate prefix-trie KV-cache hit)
  auto tw0 = std::chrono::steady_clock::now();
  sylm_score_candidates(sess, cands16, 16, scores16_warm, 0);
  auto tw1 = std::chrono::steady_clock::now();
  double warm_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
  for (int i = 0; i < 16; ++i) {
    if (std::fabs(scores16_cold[i] - scores16_warm[i]) > 1e-4f) {
      std::fprintf(stderr, "FAIL: cold/warm score mismatch at %d: %.5f vs %.5f\n", i,
                   scores16_cold[i], scores16_warm[i]);
      return 3;
    }
  }
  std::printf("[bench] Rerank 16 candidates: cold=%.3f ms | warm_hit=%.3f ms\n", cold_ms, warm_ms);
  for (int i = 0; i < 4; ++i) {
    std::printf("  cand[%d] %-12s -> %.4f\n", i, cands[i], scores[i]);
  }

  // Verify cross-keystroke incremental prefix-trie KV-cache parity
  sylm_session_trim_memory(sess);
  sylm_session_set_context(sess, ctx, std::strlen(ctx));
  const char* step1[] = {"内存", "内村"};
  const char* step2[] = {"内存写", "内存泄", "内村泄", "内存鞋"};
  float tmp_s[4] = {};
  sylm_score_candidates(sess, step1, 2, tmp_s, 0);
  sylm_score_candidates(sess, step2, 4, tmp_s, 0);
  float inc_scores[4] = {};
  auto ti0 = std::chrono::steady_clock::now();
  sylm_score_candidates(sess, cands, 4, inc_scores, 0);
  auto ti1 = std::chrono::steady_clock::now();
  double inc_ms = std::chrono::duration<double, std::milli>(ti1 - ti0).count();
  for (int i = 0; i < 4; ++i) {
    if (std::fabs(inc_scores[i] - scores[i]) > 0.25f) {
      std::fprintf(stderr, "FAIL: incremental cache mismatch at %d: %.4f vs %.4f\n", i,
                   inc_scores[i], scores[i]);
      return 4;
    }
  }
  std::printf("[ok] Cross-keystroke incremental KV-cache step: %.3f ms (top=%s)\n", inc_ms,
              inc_scores[1] > inc_scores[0] ? "内存泄漏" : "WRONG");

  // Benchmark Next-Word / Phrase Prediction
  const char* pctx = "今天天气";
  sylm_session_set_context(sess, pctx, std::strlen(pctx));
  sylm_prediction_t preds[6] = {};
  auto tp0 = std::chrono::steady_clock::now();
  int np = 0;
  for (int r = 0; r < 10; ++r) {
    np = sylm_predict_next(sess, 4, 2, 6, preds);
  }
  auto tp1 = std::chrono::steady_clock::now();
  double pred_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count() / 10.0;
  std::printf("[bench] Predict next (beam=4, steps=2): %.3f ms (n=%d)\n", pred_ms, np);
  for (int i = 0; i < np; ++i) {
    std::printf("  pred[%d] %-12s -> %.4f\n", i, preds[i].text, preds[i].score);
  }

  // Regression: rare Cantonese UTF-8 context ("我哋") must never emit broken UTF-8 / U+FFFD predictions
  const char* yue_ctx = "我哋";
  sylm_session_set_context(sess, yue_ctx, std::strlen(yue_ctx));
  sylm_prediction_t yue_preds[8] = {};
  int n_yue = sylm_predict_next(sess, 4, 3, 8, yue_preds);
  std::printf("[yue] context: %s (n=%d)\n", yue_ctx, n_yue);
  for (int i = 0; i < n_yue; ++i) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(yue_preds[i].text);
    size_t len = std::strlen(yue_preds[i].text);
    for (size_t j = 0; j < len;) {
      unsigned char b0 = p[j];
      size_t clen = 0;
      if (b0 < 0x80) clen = 1;
      else if ((b0 & 0xE0) == 0xC0) clen = 2;
      else if ((b0 & 0xF0) == 0xE0) clen = 3;
      else if ((b0 & 0xF8) == 0xF0) clen = 4;
      if (clen == 0 || j + clen > len) {
        std::fprintf(stderr, "FAIL: invalid UTF-8 byte in prediction %d\n", i);
        return 5;
      }
      for (size_t k = 1; k < clen; ++k) {
        if ((p[j + k] & 0xC0) != 0x80) {
          std::fprintf(stderr, "FAIL: invalid UTF-8 continuation in prediction %d\n", i);
          return 5;
        }
      }
      if (clen == 3 && b0 == 0xEF && p[j + 1] == 0xBF && p[j + 2] == 0xBD) {
        std::fprintf(stderr, "FAIL: U+FFFD replacement char in prediction %d\n", i);
        return 5;
      }
      j += clen;
    }
    std::printf("  yue_pred[%d] %-12s -> %.4f\n", i, yue_preds[i].text, yue_preds[i].score);
  }

  // Benchmark Code-Switching Rerank
  const char* csw_ctx = "这个 token 已经过期了，帮我 ";
  sylm_session_set_context(sess, csw_ctx, std::strlen(csw_ctx));
  const char* csw_cands[] = {"热敷", "refresh", "惹祸", "re"};
  float csw_scores[4] = {};
  sylm_score_candidates(sess, csw_cands, 4, csw_scores, 0);
  std::printf("[csw] context: %s\n", csw_ctx);
  for (int i = 0; i < 4; ++i) {
    std::printf("  cand[%d] %-12s -> %.4f\n", i, csw_cands[i], csw_scores[i]);
  }

  // Benchmark Tier-3 Constrained Pinyin Generation (cold, +1 syl incremental, repeat hit)
  sylm_session_set_context(sess, ctx, std::strlen(ctx));
  const char* t3_syls[4] = {"nei", "cun", "xie", "lou"};
  const char* t3_allowed[4] = {"内那哪", "存村寸", "泄写鞋谢", "漏楼露"};
  sylm_hypothesis_t hyps_cold[4] = {};
  auto tg0 = std::chrono::steady_clock::now();
  int ng = sylm_generate_from_pinyin(sess, t3_syls, t3_allowed, 4, 4, 4, hyps_cold);
  auto tg1 = std::chrono::steady_clock::now();
  if (ng > 0) {
    double gen_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
    sylm_hypothesis_t hyps_hit[4] = {};
    auto th0 = std::chrono::steady_clock::now();
    int nh = sylm_generate_from_pinyin(sess, t3_syls, t3_allowed, 4, 4, 4, hyps_hit);
    auto th1 = std::chrono::steady_clock::now();
    double hit_ms = std::chrono::duration<double, std::milli>(th1 - th0).count();
    if (nh != ng || std::strcmp(hyps_cold[0].text, hyps_hit[0].text) != 0) {
      std::fprintf(stderr, "FAIL: Tier-3 repeat cache mismatch\n");
      return 5;
    }
    // Verify incremental <PY> prefix reuse (3 syls -> 4 syls)
    sylm_session_trim_memory(sess);
    sylm_session_set_context(sess, ctx, std::strlen(ctx));
    sylm_hypothesis_t hyps_pre[4] = {};
    sylm_generate_from_pinyin(sess, t3_syls, t3_allowed, 3, 4, 4, hyps_pre);
    sylm_hypothesis_t hyps_inc[4] = {};
    auto tgi0 = std::chrono::steady_clock::now();
    int ni = sylm_generate_from_pinyin(sess, t3_syls, t3_allowed, 4, 4, 4, hyps_inc);
    auto tgi1 = std::chrono::steady_clock::now();
    double inc_gen_ms = std::chrono::duration<double, std::milli>(tgi1 - tgi0).count();
    if (ni != ng || std::strcmp(hyps_cold[0].text, hyps_inc[0].text) != 0 ||
        std::fabs(hyps_cold[0].score - hyps_inc[0].score) > 0.25f) {
      std::fprintf(stderr, "FAIL: Tier-3 incremental prefix mismatch: %s (%.4f) vs %s (%.4f)\n",
                   hyps_cold[0].text, hyps_cold[0].score, hyps_inc[0].text, hyps_inc[0].score);
      return 6;
    }
    std::printf("[bench] Tier-3 pinyin gen (beam=4, 4 syls): cold=%.3f ms | inc+1=%.3f ms | hit=%.3f ms (n=%d)\n",
                gen_ms, inc_gen_ms, hit_ms, ng);
    for (int i = 0; i < ng; ++i) {
      std::printf("  hyp[%d]  %-12s -> %.4f\n", i, hyps_cold[i].text, hyps_cold[i].score);
    }
  }

  sylm_session_trim_memory(sess);
  sylm_session_free(sess);
  sylm_model_free(model);
  return 0;
}
