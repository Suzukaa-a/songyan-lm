#include "songyan_lm.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

bool is_ascii_word_char(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

bool is_valid_utf8_ime_output(const char* text) {
  if (!text || text[0] == '\0') return false;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(text);
  const size_t len = std::strlen(text);
  for (size_t j = 0; j < len;) {
    unsigned char b0 = p[j];
    size_t clen = 0;
    uint32_t cp = 0;
    if (b0 < 0x80) {
      if (b0 < 0x20 || b0 == 0x7F) return false;
      clen = 1;
      cp = b0;
    } else if ((b0 & 0xE0) == 0xC0) {
      clen = 2;
      if (j + 2 > len || (p[j + 1] & 0xC0) != 0x80) return false;
      cp = ((b0 & 0x1Fu) << 6) | (p[j + 1] & 0x3Fu);
      if (cp < 0x80) return false;
    } else if ((b0 & 0xF0) == 0xE0) {
      clen = 3;
      if (j + 3 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80) return false;
      cp = ((b0 & 0x0Fu) << 12) | ((p[j + 1] & 0x3Fu) << 6) | (p[j + 2] & 0x3Fu);
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    } else if ((b0 & 0xF8) == 0xF0) {
      clen = 4;
      if (j + 4 > len || (p[j + 1] & 0xC0) != 0x80 || (p[j + 2] & 0xC0) != 0x80 ||
          (p[j + 3] & 0xC0) != 0x80) {
        return false;
      }
      cp = ((b0 & 0x07u) << 18) | ((p[j + 1] & 0x3Fu) << 12) | ((p[j + 2] & 0x3Fu) << 6) |
           (p[j + 3] & 0x3Fu);
      if (cp < 0x10000 || cp > 0x10FFFF) return false;
    } else {
      return false;
    }
    if (cp == 0xFFFD) return false;
    j += clen;
  }
  return true;
}

bool is_disallowed_punct(const std::string& s) {
  return s == "，" || s == "。" || s == "！" || s == "？" || s == "、" || s == "；" || s == "：" ||
         s == "," || s == "." || s == "!" || s == "?" || s == ":" || s == ";" || s == "-" ||
         s == " ";
}

struct SynthHeader {
  char magic[4];
  uint32_t version;
  uint32_t vocab_size;
  uint32_t d_model;
  uint32_t n_layers;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t d_ff;
  uint32_t max_seq_len;
  uint32_t flags;
  float rope_theta;
  float rms_norm_eps;
  uint64_t tok_offset;
  uint64_t tok_size;
  uint64_t weights_offset;
  uint32_t conv_kernel;
  uint32_t qat_group_size;
};

size_t synth_align_up(size_t n) { return (n + 63u) & ~size_t(63u); }

void synth_pad_to(std::vector<uint8_t>& buf, size_t target) {
  if (buf.size() < target) buf.resize(target, 0);
}

void synth_append(std::vector<uint8_t>& buf, const void* data, size_t n) {
  const auto* p = static_cast<const uint8_t*>(data);
  buf.insert(buf.end(), p, p + n);
}

void synth_append_q8_zeros(std::vector<uint8_t>& buf, uint32_t rows, uint32_t cols) {
  synth_pad_to(buf, synth_align_up(buf.size()));
  std::vector<int8_t> data(static_cast<size_t>(rows) * cols, 0);
  synth_append(buf, data.data(), data.size());
  synth_pad_to(buf, synth_align_up(buf.size()));
  std::vector<float> scales(rows, 0.01f);
  synth_append(buf, scales.data(), scales.size() * sizeof(float));
}

void synth_append_fp32(std::vector<uint8_t>& buf, size_t count, float val) {
  synth_pad_to(buf, synth_align_up(buf.size()));
  std::vector<float> v(count, val);
  synth_append(buf, v.data(), v.size() * sizeof(float));
}

int run_ime_flags_self_test() {
  // Build a deterministic tiny .sylm v1 model where all transformer layers are zero-weight
  // residual pass-throughs, so final_hidden == rms_norm(tok_emb[last_token]).
  // That lets us control exact logit rankings across bad, punctuation, ASCII-word, and CJK tokens.
  const uint32_t d_model = 16;
  const uint32_t n_layers = 1;
  const uint32_t n_heads = 2;
  const uint32_t n_kv_heads = 2;
  const uint32_t d_ff = 32;
  const uint32_t max_seq_len = 64;

  std::vector<std::string> toks(260);
  toks[0] = "<pad>";
  toks[1] = "<bos>";
  toks[2] = "<eos>";
  toks[3] = "<unk>";
  for (uint32_t b = 0; b < 256; ++b) {
    toks[4 + b] = std::string(1, static_cast<char>(b));
  }

  auto add_tok = [&](const std::string& s) -> uint32_t {
    uint32_t id = static_cast<uint32_t>(toks.size());
    toks.push_back(s);
    return id;
  };

  // Edge-case always-bad tokens (must never be emitted)
  const uint32_t id_empty = add_tok("");
  const uint32_t id_spaces = add_tok("   ");
  const uint32_t id_fffd = add_tok("\xEF\xBF\xBD");
  const uint32_t id_overlong = add_tok("\xC0\xAF");
  const uint32_t id_trunc = add_tok("\xE4\xB8");
  const uint32_t id_surrogate = add_tok("\xED\xA0\x80");
  const uint32_t id_ctrl = add_tok("\x01");
  const uint32_t id_del = add_tok("\x7F");

  // All 15 disallowed punctuation tokens
  const std::vector<std::string> punct_list = {
      "，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ":", ";", "-", " "};
  std::vector<uint32_t> punct_ids;
  for (const auto& p : punct_list) punct_ids.push_back(add_tok(p));

  // ASCII-word tokens
  const uint32_t id_pr = add_tok("PR");
  const uint32_t id_o = add_tok("O");
  const uint32_t id_o_under = add_tok("O_");
  const uint32_t id_under = add_tok("_foo");
  const uint32_t id_digit = add_tok("9x");

  // Valid CJK tokens
  const uint32_t id_han1 = add_tok("真");
  const uint32_t id_han2 = add_tok("好");
  const uint32_t id_han3 = add_tok("啊");
  const uint32_t id_yue = add_tok("我哋");

  const uint32_t V = static_cast<uint32_t>(toks.size());

  // Construct tok_emb [V, d_model] with positive weights along dim 0 so dot(h, tok_emb[tid])
  // orders tokens strictly by their dim-0 value * scale.
  std::vector<int8_t> emb_q(static_cast<size_t>(V) * d_model, 0);
  std::vector<float> emb_s(V, 0.01f);
  auto set_emb = [&](uint32_t tid, int8_t v0, float scale) {
    emb_q[static_cast<size_t>(tid) * d_model] = v0;
    emb_s[tid] = scale;
  };

  // Context tokens have positive dim-0 so residual hidden state points along +dim 0.
  set_emb(1, 64, 0.05f);  // <bos>
  set_emb(id_pr, 64, 0.05f);
  set_emb(id_yue, 64, 0.05f);

  // Give always-bad tokens huge scores so any regression in filtering immediately surfaces.
  for (uint32_t bad_id : {0u, 1u, 2u, 3u, 4u + 0x0Au, 4u + 0x7Fu, 4u + 0x80u, 4u + 0xFFu, id_empty,
                          id_spaces, id_fffd, id_overlong, id_trunc, id_surrogate, id_ctrl,
                          id_del}) {
    set_emb(bad_id, 127, 2.0f);
  }
  // Give punctuation high scores: "，" is #1 overall (verifying step-0 allows it as a 1-token
  // candidate while step-1+ never expands from it or appends it), and CJK tokens rank in top-4
  // so multi-token beam expansion is also exercised on "PR" context.
  for (uint32_t pid : punct_ids) {
    set_emb(pid, 108, 0.70f);
  }
  set_emb(punct_ids[0], 125, 1.0f);  // "，" top punctuation

  // Give ASCII-word tokens higher scores than CJK so blocking in sylm_predict_next vs allowing
  // in sylm_complete_prefix is unambiguously distinguishable.
  set_emb(id_o, 124, 0.95f);
  set_emb(id_o_under, 122, 0.92f);
  set_emb(id_under, 121, 0.91f);
  set_emb(id_digit, 119, 0.90f);

  // Valid CJK tokens (rank #2-#4 after "，" when ASCII-word tokens are blocked)
  set_emb(id_han1, 115, 0.85f);
  set_emb(id_han2, 112, 0.80f);
  set_emb(id_han3, 110, 0.75f);

  std::vector<uint8_t> tok_blob;
  std::vector<uint16_t> lens(V);
  for (uint32_t i = 0; i < V; ++i) lens[i] = static_cast<uint16_t>(toks[i].size());
  synth_append(tok_blob, lens.data(), lens.size() * sizeof(uint16_t));
  for (uint32_t i = 0; i < V; ++i) synth_append(tok_blob, toks[i].data(), toks[i].size());

  std::vector<uint8_t> buf(128, 0);
  uint64_t tok_offset = buf.size();
  synth_append(buf, tok_blob.data(), tok_blob.size());
  synth_pad_to(buf, synth_align_up(buf.size()));
  uint64_t weights_offset = buf.size();

  // tok_emb
  synth_pad_to(buf, synth_align_up(buf.size()));
  synth_append(buf, emb_q.data(), emb_q.size());
  synth_pad_to(buf, synth_align_up(buf.size()));
  synth_append(buf, emb_s.data(), emb_s.size() * sizeof(float));

  // 1 zero-weight layer (pure residual pass-through)
  synth_append_fp32(buf, d_model, 1.0f);
  synth_append_q8_zeros(buf, d_model, d_model);
  synth_append_q8_zeros(buf, d_model, d_model);
  synth_append_q8_zeros(buf, d_model, d_model);
  synth_append_q8_zeros(buf, d_model, d_model);
  synth_append_fp32(buf, d_model, 1.0f);
  synth_append_q8_zeros(buf, d_ff, d_model);
  synth_append_q8_zeros(buf, d_ff, d_model);
  synth_append_q8_zeros(buf, d_model, d_ff);
  synth_append_fp32(buf, d_model, 1.0f);

  SynthHeader h{};
  std::memcpy(h.magic, "SYLM", 4);
  h.version = 1;
  h.vocab_size = V;
  h.d_model = d_model;
  h.n_layers = n_layers;
  h.n_heads = n_heads;
  h.n_kv_heads = n_kv_heads;
  h.d_ff = d_ff;
  h.max_seq_len = max_seq_len;
  h.flags = 0;
  h.rope_theta = 10000.0f;
  h.rms_norm_eps = 1e-5f;
  h.tok_offset = tok_offset;
  h.tok_size = tok_blob.size();
  h.weights_offset = weights_offset;
  std::memcpy(buf.data(), &h, sizeof(SynthHeader));

  const std::string path = "/tmp/sylm_ime_flags_selftest.sylm";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  }

  sylm_model_t* model = sylm_model_load_mmap(path.c_str());
  std::remove(path.c_str());
  if (!model) {
    std::fprintf(stderr, "FAIL[self-test]: failed to load synthetic model\n");
    return 10;
  }

  sylm_session_t* sess = sylm_session_create(model);

  // 1) Post-commit prediction after ASCII word "PR":
  //    - Always-bad tokens must never appear.
  //    - ASCII-word-starting tokens ("O", "O_", "_foo", "9x") must be blocked at step 0.
  //    - Step-0 punctuation ("，") is allowed as a 1-token prediction, but must never be
  //      expanded into a multi-token candidate or appended at step 1+.
  sylm_session_set_context(sess, "PR", 2);
  sylm_prediction_t pr_preds[8] = {};
  int n_pr = sylm_predict_next(sess, 4, 3, 8, pr_preds);
  if (n_pr <= 0) {
    std::fprintf(stderr, "FAIL[self-test]: expected predictions after 'PR'\n");
    sylm_session_free(sess);
    sylm_model_free(model);
    return 11;
  }
  bool saw_step0_comma = false;
  bool saw_multi_token = false;
  for (int i = 0; i < n_pr; ++i) {
    const std::string txt(pr_preds[i].text);
    if (!is_valid_utf8_ime_output(pr_preds[i].text)) {
      std::fprintf(stderr, "FAIL[self-test]: invalid UTF-8 in PR pred %d\n", i);
      sylm_session_free(sess);
      sylm_model_free(model);
      return 12;
    }
    if (is_ascii_word_char(static_cast<unsigned char>(txt.front()))) {
      std::fprintf(stderr, "FAIL[self-test]: ASCII-word token '%s' not blocked after 'PR'\n",
                   txt.c_str());
      sylm_session_free(sess);
      sylm_model_free(model);
      return 13;
    }
    if (txt == "，") {
      saw_step0_comma = true;
    } else if (!is_disallowed_punct(txt)) {
      if (txt.size() > 3) saw_multi_token = true;
      for (const auto& p : punct_list) {
        if (txt.find(p) != std::string::npos) {
          std::fprintf(stderr, "FAIL[self-test]: disallowed punct '%s' leaked into multi-token '%s'\n",
                       p.c_str(), txt.c_str());
          sylm_session_free(sess);
          sylm_model_free(model);
          return 14;
        }
      }
    }
  }
  if (!saw_step0_comma || !saw_multi_token) {
    std::fprintf(stderr, "FAIL[self-test]: expected step-0 '，' and multi-token CJK expansion\n");
    sylm_session_free(sess);
    sylm_model_free(model);
    return 15;
  }

  // 2) Prefix completion on "PR" (allow_ascii_word_continuation=true):
  //    - ASCII-word continuations MUST be allowed and appear in top predictions.
  //    - Always-bad tokens and step-1+ punctuation must still be filtered.
  sylm_session_set_context(sess, "我哋", std::strlen("我哋"));
  sylm_prediction_t comp_preds[8] = {};
  int n_comp = sylm_complete_prefix(sess, "PR", 2, 2, 8, comp_preds);
  if (n_comp <= 0) {
    std::fprintf(stderr, "FAIL[self-test]: expected completions for prefix 'PR'\n");
    sylm_session_free(sess);
    sylm_model_free(model);
    return 16;
  }
  bool saw_ascii_cont = false;
  for (int i = 0; i < n_comp; ++i) {
    const std::string txt(comp_preds[i].text);
    if (!is_valid_utf8_ime_output(comp_preds[i].text)) {
      std::fprintf(stderr, "FAIL[self-test]: invalid UTF-8 in complete_prefix pred %d\n", i);
      sylm_session_free(sess);
      sylm_model_free(model);
      return 17;
    }
    if (is_ascii_word_char(static_cast<unsigned char>(txt.front()))) saw_ascii_cont = true;
    if (!is_disallowed_punct(txt) &&
        (txt.find("，") != std::string::npos || txt.find("。") != std::string::npos)) {
      std::fprintf(stderr, "FAIL[self-test]: disallowed punct in multi-token completion '%s'\n",
                   txt.c_str());
      sylm_session_free(sess);
      sylm_model_free(model);
      return 18;
    }
  }
  if (!saw_ascii_cont) {
    std::fprintf(stderr, "FAIL[self-test]: expected ASCII continuation in sylm_complete_prefix\n");
    sylm_session_free(sess);
    sylm_model_free(model);
    return 19;
  }

  // 3) Read-only sharing of precomputed ime_token_flags across concurrent sessions.
  int thread_err = 0;
  auto worker = [&]() {
    sylm_session_t* s = sylm_session_create(model);
    sylm_session_set_context(s, "PR", 2);
    sylm_prediction_t local[8] = {};
    for (int r = 0; r < 10; ++r) {
      int n = sylm_predict_next(s, 4, 3, 8, local);
      if (n != n_pr) {
        thread_err = 1;
        break;
      }
      for (int i = 0; i < n; ++i) {
        if (std::strcmp(local[i].text, pr_preds[i].text) != 0 ||
            std::fabs(local[i].score - pr_preds[i].score) > 1e-6f) {
          thread_err = 2;
          break;
        }
      }
    }
    sylm_session_free(s);
  };
  std::thread t1(worker);
  std::thread t2(worker);
  t1.join();
  t2.join();
  if (thread_err != 0) {
    std::fprintf(stderr, "FAIL[self-test]: concurrent session mismatch (%d)\n", thread_err);
    sylm_session_free(sess);
    sylm_model_free(model);
    return 20;
  }

  sylm_session_free(sess);
  sylm_model_free(model);
  std::printf("[ok] IME token flags self-test PASS (pr=%d, comp=%d)\n", n_pr, n_comp);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
    return run_ime_flags_self_test();
  }
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <model.sylm> | --self-test\n", argv[0]);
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
    if (!is_valid_utf8_ime_output(preds[i].text)) {
      std::fprintf(stderr, "FAIL: invalid UTF-8 in predict_next %d\n", i);
      return 5;
    }
    std::printf("  pred[%d] %-12s -> %.4f\n", i, preds[i].text, preds[i].score);
  }

  // Regression: deterministic predict_next + ASCII-word blocking + complete_prefix UTF-8 validity
  {
    sylm_prediction_t preds_repeat[6] = {};
    int np_rep = sylm_predict_next(sess, 4, 2, 6, preds_repeat);
    if (np_rep != np) {
      std::fprintf(stderr, "FAIL: predict_next count mismatch (%d vs %d)\n", np_rep, np);
      return 5;
    }
    for (int i = 0; i < np; ++i) {
      if (std::strcmp(preds[i].text, preds_repeat[i].text) != 0 ||
          std::fabs(preds[i].score - preds_repeat[i].score) > 1e-5f) {
        std::fprintf(stderr, "FAIL: predict_next determinism mismatch at %d\n", i);
        return 5;
      }
    }

    const char* ascii_ctx = "PR";
    sylm_session_set_context(sess, ascii_ctx, std::strlen(ascii_ctx));
    sylm_prediction_t ascii_preds[6] = {};
    int n_ascii = sylm_predict_next(sess, 4, 2, 6, ascii_preds);
    for (int i = 0; i < n_ascii; ++i) {
      if (!is_valid_utf8_ime_output(ascii_preds[i].text) ||
          is_ascii_word_char(static_cast<unsigned char>(ascii_preds[i].text[0]))) {
        std::fprintf(stderr, "FAIL: invalid or unblocked ASCII pred '%s'\n", ascii_preds[i].text);
        return 5;
      }
    }

    sylm_session_set_context(sess, pctx, std::strlen(pctx));
    sylm_prediction_t comp_preds[6] = {};
    int n_comp = sylm_complete_prefix(sess, "PR", 2, 2, 6, comp_preds);
    for (int i = 0; i < n_comp; ++i) {
      if (!is_valid_utf8_ime_output(comp_preds[i].text)) {
        std::fprintf(stderr, "FAIL: invalid UTF-8 in complete_prefix %d\n", i);
        return 5;
      }
    }
  }

  // Regression: rare Cantonese UTF-8 context ("我哋") must never emit broken UTF-8 / U+FFFD predictions
  const char* yue_ctx = "我哋";
  sylm_session_set_context(sess, yue_ctx, std::strlen(yue_ctx));
  sylm_prediction_t yue_preds[8] = {};
  int n_yue = sylm_predict_next(sess, 4, 3, 8, yue_preds);
  std::printf("[yue] context: %s (n=%d)\n", yue_ctx, n_yue);
  for (int i = 0; i < n_yue; ++i) {
    if (!is_valid_utf8_ime_output(yue_preds[i].text)) {
      std::fprintf(stderr, "FAIL: invalid UTF-8 or U+FFFD in prediction %d\n", i);
      return 5;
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

  // Test Mode 5a (sylm_score_token_profile) + Mode 5b (sylm_patch_span) on real typo + homophone cases
  {
    sylm_session_set_context(sess, "", 0);
    const char* noisy_sent = "刚睡醒脑子还有点慢胡呢";
    float full_sc = 0.0f;
    sylm_score_candidates(sess, &noisy_sent, 1, &full_sc, 0);

    float prof[32] = {};
    auto tp0 = std::chrono::steady_clock::now();
    int n_prof = sylm_score_token_profile(sess, noisy_sent, prof, 32);
    auto tp1 = std::chrono::steady_clock::now();
    double prof_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    if (n_prof != 11) {
      std::fprintf(stderr, "FAIL: expected 11 char scores, got %d\n", n_prof);
      return 7;
    }
    float prof_sum = 0.0f;
    int worst_i = 0;
    for (int i = 0; i < n_prof; ++i) {
      prof_sum += prof[i];
      if (prof[i] < prof[worst_i]) worst_i = i;
    }
    if (std::fabs(prof_sum - full_sc) > 1e-3f) {
      std::fprintf(stderr, "FAIL: profile sum %.4f != full_score %.4f\n", prof_sum, full_sc);
      return 7;
    }
    std::printf("[bench] Mode 5a profile (11 chars, cache hit): %.3f ms | sum=%.3f | worst_idx=%d (%.2f)\n",
                prof_ms, prof_sum, worst_i, prof[worst_i]);

    // Surgical 2-char patch on "慢胡" (mj->mi neighbor union + hu) with suffix "呢"
    const char* p_allowed[2] = {"慢漫曼蔓迷米密秘觅咪", "胡湖护互糊乎虎呼"};
    const float pen0[10] = {0.f, 0.f, 0.f, 0.f, -1.8f, -1.8f, -1.8f, -1.8f, -1.8f, -1.8f};
    const float pen1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float* p_pens[2] = {pen0, pen1};
    sylm_hypothesis_t patch_hyps[4] = {};
    auto ts0 = std::chrono::steady_clock::now();
    int np = sylm_patch_span(sess, "刚睡醒脑子还有点", p_allowed, p_pens, 2, "呢", 4, 4, patch_hyps);
    auto ts1 = std::chrono::steady_clock::now();
    double patch_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    std::printf("[bench] Mode 5b sylm_patch_span (prefix=8 cached, span=2, suf=1): %.3f ms (n=%d)\n",
                patch_ms, np);
    for (int i = 0; i < np; ++i) {
      std::printf("  patch[%d] %-24s -> %.4f (delta=%.2f)\n", i, patch_hyps[i].text,
                  patch_hyps[i].score, patch_hyps[i].score - full_sc);
    }
    if (np <= 0 || std::strcmp(patch_hyps[0].text, "刚睡醒脑子还有点迷糊呢") != 0) {
      std::fprintf(stderr, "FAIL: expected surgical patch '刚睡醒脑子还有点迷糊呢', got '%s'\n",
                   np > 0 ? patch_hyps[0].text : "(none)");
      return 8;
    }
  }

  // Test zero-compute commit KV-cache transfer (cand_pool -> k_cache/v_cache/conv_hist)
  {
    const char* base_ctx = "早上好，";
    const char* cand_txt = "今天天气真不错";
    const char* full_ctx = "早上好，今天天气真不错";

    // Cold reference
    sylm_session_trim_memory(sess);
    sylm_session_set_context(sess, base_ctx, std::strlen(base_ctx));
    auto tc0 = std::chrono::steady_clock::now();
    sylm_session_set_context(sess, full_ctx, std::strlen(full_ctx));
    auto tc1 = std::chrono::steady_clock::now();
    double cold_commit_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
    sylm_prediction_t cold_preds[4] = {};
    int nc = sylm_predict_next(sess, 4, 2, 4, cold_preds);

    // Warm commit transfer: score candidate first so its prefix is in cand_pool, then commit
    sylm_session_trim_memory(sess);
    sylm_session_set_context(sess, base_ctx, std::strlen(base_ctx));
    float sc = 0.0f;
    sylm_score_candidates(sess, &cand_txt, 1, &sc, 0);
    auto tw0 = std::chrono::steady_clock::now();
    sylm_session_set_context(sess, full_ctx, std::strlen(full_ctx));
    auto tw1 = std::chrono::steady_clock::now();
    double warm_commit_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    sylm_prediction_t warm_preds[4] = {};
    int nw = sylm_predict_next(sess, 4, 2, 4, warm_preds);

    if (nc <= 0 || nw != nc || std::strcmp(cold_preds[0].text, warm_preds[0].text) != 0 ||
        std::fabs(cold_preds[0].score - warm_preds[0].score) > 0.02f) {
      std::fprintf(stderr, "FAIL: commit KV-cache transfer mismatch: cold=%s(%.4f) vs warm=%s(%.4f)\n",
                   nc > 0 ? cold_preds[0].text : "", nc > 0 ? cold_preds[0].score : 0.0f,
                   nw > 0 ? warm_preds[0].text : "", nw > 0 ? warm_preds[0].score : 0.0f);
      return 9;
    }
    std::printf("[bench] Commit KV transfer (7 chars): cold=%.3f ms -> warm=%.3f ms (%.1fx faster, top=%s %.4f)\n",
                cold_commit_ms, warm_commit_ms, cold_commit_ms / std::max(0.01, warm_commit_ms),
                warm_preds[0].text, warm_preds[0].score);
  }

  sylm_session_trim_memory(sess);
  sylm_session_free(sess);
  sylm_model_free(model);
  return 0;
}
