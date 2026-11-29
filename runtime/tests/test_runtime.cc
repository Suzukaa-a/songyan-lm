#include "songyan_lm.h"

#include <chrono>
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

  // Warmup
  sylm_score_candidates(sess, cands, 4, scores, 0);

  // Benchmark Rerank (16 candidates)
  const char* cands16[16] = {
      "内存写漏", "内存泄漏", "内村泄漏", "内存鞋楼",
      "内存溢出", "内存占用", "内存不足", "内存告警",
      "系统崩溃", "服务挂了", "进程重启", "接口超时",
      "线程死锁", "磁盘满了", "网络异常", "配置错误",
  };
  float scores16[16] = {};
  constexpr int kRuns = 20;
  auto t0 = std::chrono::steady_clock::now();
  for (int r = 0; r < kRuns; ++r) {
    sylm_score_candidates(sess, cands16, 16, scores16, 0);
  }
  auto t1 = std::chrono::steady_clock::now();
  double rerank16_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kRuns;

  std::printf("[bench] Rerank 16 candidates (self-norm, KV-cache): %.3f ms\n", rerank16_ms);
  for (int i = 0; i < 4; ++i) {
    std::printf("  cand[%d] %-12s -> %.4f\n", i, cands[i], scores[i]);
  }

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

  sylm_session_trim_memory(sess);
  sylm_session_free(sess);
  sylm_model_free(model);
  return 0;
}
