// Edge cases of sylm_patch_span and thread-pool parity (pool vs single thread) on a real model.
//
// Usage: test_runtime_edge <model.sylm>             run all checks
//        test_runtime_edge <model.sylm> --emit       print scores only (used by the parity check)
#include "songyan_lm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                 \
  do {                                                                              \
    if (!(cond)) {                                                                  \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                                 \
    }                                                                               \
  } while (0)

const char* kCtx = "服务器跑了一晚上突然崩溃了，排查发现是";
const char* kCands[] = {"内存写漏", "内存泄漏", "内村泄漏", "内存鞋楼", "内存溢出", "内存占用",
                        "内存不足", "内存告警", "系统崩溃", "服务挂了", "进程重启", "接口超时",
                        "线程死锁", "磁盘满了", "网络异常", "配置错误"};
constexpr size_t kNumCands = sizeof(kCands) / sizeof(kCands[0]);

// Scores that exercise batched GEMMs + parallel GQA attention (16 candidates) and a constrained
// patch; printed with full precision so separate processes with different SYLM_NUM_THREADS can be
// compared.
void EmitScores(sylm_session_t* sess) {
  sylm_session_set_context(sess, kCtx, std::strlen(kCtx));
  float scores[kNumCands] = {};
  sylm_score_candidates(sess, kCands, kNumCands, scores, 0);
  for (float s : scores) std::printf("%.6f\n", s);
  const char* allowed[2] = {"泄写鞋谢", "漏露楼"};
  sylm_hypothesis_t hyps[4] = {};
  const int n = sylm_patch_span(sess, "内存", allowed, nullptr, 2, "了", 4, 4, hyps);
  for (int i = 0; i < n; ++i) std::printf("%s %.6f\n", hyps[i].text, hyps[i].score);

  // Also emit scores after a longer batched prefill + trim_memory cycle to exercise parallel GQA
  // above the work threshold.
  sylm_session_trim_memory(sess);
  const std::string long_ctx = std::string(kCtx) + kCtx;
  sylm_session_set_context(sess, long_ctx.c_str(), long_ctx.size());
  float long_scores[kNumCands] = {};
  sylm_score_candidates(sess, kCands, kNumCands, long_scores, 0);
  for (float s : long_scores) std::printf("%.6f\n", s);
}

std::vector<size_t> Utf8CharEnds(const std::string& s) {
  std::vector<size_t> ends;
  for (size_t i = 0; i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    size_t clen = 1;
    if ((b & 0xE0) == 0xC0) clen = 2;
    else if ((b & 0xF0) == 0xE0) clen = 3;
    else if ((b & 0xF8) == 0xF0) clen = 4;
    i += clen;
    if (i <= s.size()) ends.push_back(i);
  }
  return ends;
}

// Regression test: verify numerical parity between batched trie attention (forward_trie_batch +
// step_pool_batch) and sequential single-token step_token execution, plus trim_memory scratch
// release/reallocation.
void TestBatchedVsStepTokenParity(const sylm_model_t* model) {
  sylm_session_t* s_seq = sylm_session_create(model);
  sylm_session_t* s_bat = sylm_session_create(model);
  CHECK(s_seq != nullptr && s_bat != nullptr);
  if (!s_seq || !s_bat) {
    sylm_session_free(s_seq);
    sylm_session_free(s_bat);
    return;
  }

  const std::string ctx = std::string(kCtx) + kCtx;
  // Build context sequentially (1 UTF-8 character at a time -> step_token).
  CHECK(sylm_session_set_context(s_seq, "", 0) >= 1);
  for (size_t end : Utf8CharEnds(ctx)) {
    CHECK(sylm_session_set_context(s_seq, ctx.c_str(), end) >= 1);
  }

  // Build context in one batched call (forward_trie_batch) and score 16 candidates (step_pool_batch).
  CHECK(sylm_session_set_context(s_bat, ctx.c_str(), ctx.size()) >= 1);
  float bat_scores[kNumCands] = {};
  CHECK(sylm_score_candidates(s_bat, kCands, kNumCands, bat_scores, 0) == 0);

  // Compare first 4 multi-token candidates against sequential step_token scoring.
  for (size_t c = 0; c < 4; ++c) {
    sylm_session_set_context(s_seq, ctx.c_str(), ctx.size());
    const std::string cand = kCands[c];
    const auto ends = Utf8CharEnds(cand);
    float seq_score = 0.0f;
    size_t prev = 0;
    std::string cur_ctx = ctx;
    for (size_t end : ends) {
      const std::string ch = cand.substr(prev, end - prev);
      const char* ch_p = ch.c_str();
      float ch_s = 0.0f;
      CHECK(sylm_score_candidates(s_seq, &ch_p, 1, &ch_s, 0) == 0);
      seq_score += ch_s;
      cur_ctx += ch;
      sylm_session_set_context(s_seq, cur_ctx.c_str(), cur_ctx.size());
      prev = end;
    }
    const float diff = std::fabs(bat_scores[c] - seq_score);
    if (diff > 1e-2f) {
      std::fprintf(stderr, "batched vs step_token mismatch at cand %zu: %.6f vs %.6f (diff=%.6f)\n",
                   c, bat_scores[c], seq_score, diff);
      ++g_failures;
    }
  }

  // Trim all session caches/scratch buffers and re-run to verify lazy reallocation parity.
  sylm_session_trim_memory(s_bat);
  CHECK(sylm_session_set_context(s_bat, ctx.c_str(), ctx.size()) >= 1);
  float after_trim[kNumCands] = {};
  CHECK(sylm_score_candidates(s_bat, kCands, kNumCands, after_trim, 0) == 0);
  for (size_t i = 0; i < kNumCands; ++i) {
    CHECK(std::fabs(after_trim[i] - bat_scores[i]) < 1e-4f);
  }

  sylm_session_trim_memory(s_seq);
  sylm_session_trim_memory(s_bat);
  sylm_session_free(s_seq);
  sylm_session_free(s_bat);
}

std::string RunChild(const char* self, const char* model, int threads) {
  std::string cmd = "SYLM_NUM_THREADS=" + std::to_string(threads) + " '" + self + "' '" + model +
                    "' --emit";
  std::string out;
  if (FILE* p = popen(cmd.c_str(), "r")) {
    char buf[256];
    while (std::fgets(buf, sizeof buf, p)) out += buf;
    if (pclose(p) != 0) out = "child failed";
  }
  return out;
}

void TestPatchSpanEdges(sylm_session_t* sess) {
  sylm_session_set_context(sess, kCtx, std::strlen(kCtx));
  sylm_hypothesis_t hyps[8] = {};
  const char* ok2[2] = {"泄写鞋", "漏楼"};
  const float pen_a[3] = {0.0f, 0.0f, 0.0f};
  const float pen_b[2] = {0.0f, 0.0f};

  CHECK(sylm_patch_span(nullptr, "内存", ok2, nullptr, 2, "", 4, 4, hyps) == 0);
  CHECK(sylm_patch_span(sess, "内存", nullptr, nullptr, 2, "", 4, 4, hyps) == 0);
  CHECK(sylm_patch_span(sess, "内存", ok2, nullptr, 2, "", 4, 4, nullptr) == 0);
  CHECK(sylm_patch_span(sess, "内存", ok2, nullptr, 0, "", 4, 4, hyps) == 0);
  const char* seven[7] = {"泄", "泄", "泄", "泄", "泄", "泄", "泄"};
  CHECK(sylm_patch_span(sess, "", seven, nullptr, 7, "", 4, 4, hyps) == 0);
  CHECK(sylm_patch_span(sess, "内存", ok2, nullptr, 2, "", 4, 0, hyps) == 0);
  const char* empty_step[2] = {"泄", ""};
  CHECK(sylm_patch_span(sess, "内存", empty_step, nullptr, 2, "", 4, 4, hyps) == 0);
  const char* null_step[2] = {"泄", nullptr};
  CHECK(sylm_patch_span(sess, "内存", null_step, nullptr, 2, "", 4, 4, hyps) == 0);

  // Prefix + span + suffix longer than the model's context window is rejected, not truncated.
  std::string long_prefix;
  for (int i = 0; i < 4096; ++i) long_prefix += "内";
  CHECK(sylm_patch_span(sess, long_prefix.c_str(), ok2, nullptr, 2, "", 4, 4, hyps) == 0);

  // Normal call: top_k clamps to beam_width, results are sorted and well-formed.
  int n = sylm_patch_span(sess, "内存", ok2, nullptr, 2, "了", 2, 8, hyps);
  CHECK(n >= 1 && n <= 2);
  for (int i = 0; i < n; ++i) {
    const std::string t = hyps[i].text;
    CHECK(t.rfind("内存", 0) == 0);
    CHECK(t.size() >= 3 && t.compare(t.size() - 3, 3, "了") == 0);
    CHECK(std::isfinite(hyps[i].score));
    if (i > 0) CHECK(hyps[i - 1].score >= hyps[i].score);
  }
  CHECK(n >= 1 && std::string(hyps[0].text) == "内存泄漏了");

  // Single character span with duplicates in the allow list behaves like the unique list.
  sylm_hypothesis_t a[4] = {}, b[4] = {};
  const char* dup[1] = {"漏漏漏楼"};
  const char* uniq[1] = {"漏楼"};
  const int na = sylm_patch_span(sess, "内存泄", dup, nullptr, 1, "", 4, 4, a);
  const int nb = sylm_patch_span(sess, "内存泄", uniq, nullptr, 1, "", 4, 4, b);
  CHECK(na == nb);
  for (int i = 0; i < na && i < nb; ++i) {
    CHECK(std::strcmp(a[i].text, b[i].text) == 0 && std::fabs(a[i].score - b[i].score) < 1e-4f);
  }

  // A large penalty demotes the otherwise-best character; scores include the penalty.
  const char* three[2] = {"泄写鞋", "漏楼"};
  const float* pens[2] = {pen_a, pen_b};
  float heavy[3] = {-50.0f, 0.0f, 0.0f};
  const float* pens_heavy[2] = {heavy, pen_b};
  sylm_hypothesis_t base[4] = {}, demoted[4] = {};
  const int n0 = sylm_patch_span(sess, "内存", three, pens, 2, "", 4, 4, base);
  const int n1 = sylm_patch_span(sess, "内存", three, pens_heavy, 2, "", 4, 4, demoted);
  CHECK(n0 >= 1 && n1 >= 1);
  CHECK(std::strcmp(base[0].text, "内存泄漏") == 0);
  CHECK(n1 >= 1 && std::strstr(demoted[0].text, "泄") == nullptr);

  // Characters unknown to the tokenizer are skipped; a step with none known fails.
  const char* unknown[2] = {"\xF0\x9F\x80\x84", "漏"};
  CHECK(sylm_patch_span(sess, "内存", unknown, nullptr, 2, "", 4, 4, hyps) == 0);

  // Repeated identical calls are deterministic (cand_pool cache hits).
  sylm_hypothesis_t again[4] = {};
  const int n2 = sylm_patch_span(sess, "内存", three, pens, 2, "", 4, 4, again);
  CHECK(n2 == n0);
  for (int i = 0; i < n0 && i < n2; ++i) {
    CHECK(std::strcmp(base[i].text, again[i].text) == 0 &&
          std::fabs(base[i].score - again[i].score) < 1e-4f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model.sylm> [--emit]\n", argv[0]);
    return 2;
  }
  sylm_model_t* model = sylm_model_load_mmap(argv[1]);
  if (!model) {
    std::fprintf(stderr, "Failed to load %s\n", argv[1]);
    return 2;
  }
  sylm_session_t* sess = sylm_session_create(model);
  if (argc >= 3 && std::strcmp(argv[2], "--emit") == 0) {
    TestBatchedVsStepTokenParity(model);
    EmitScores(sess);
    sylm_session_free(sess);
    sylm_model_free(model);
    return g_failures ? 1 : 0;
  }

  TestPatchSpanEdges(sess);
  TestBatchedVsStepTokenParity(model);

  // Thread-pool parity: the pool (and its inline fallback when workers are late) must give the
  // same numbers as a single thread. Oversubscribed runs make late workers likely.
  const std::string serial = RunChild(argv[0], argv[1], 1);
  CHECK(!serial.empty() && serial != "child failed");
  for (int threads : {2, 4, 8}) {
    for (int rep = 0; rep < 3; ++rep) {
      const std::string pooled = RunChild(argv[0], argv[1], threads);
      if (pooled != serial) {
        std::fprintf(stderr, "parity mismatch with %d threads:\n%s---\n%s", threads,
                     serial.c_str(), pooled.c_str());
        ++g_failures;
      }
    }
  }

  sylm_session_free(sess);
  sylm_model_free(model);
  if (g_failures) {
    std::fprintf(stderr, "test_runtime_edge: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_runtime_edge: PASS\n");
  return 0;
}
