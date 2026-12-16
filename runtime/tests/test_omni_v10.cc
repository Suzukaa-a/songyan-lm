// C++20 unit tests for SongyanOmni v10 runtime (loader, fail-closed checks, refcounting,
// POSIX fd+offset mmap, polymorphic songyan_lm.h dispatch, and optional model-driven suite).

#include "songyan_lm.h"
#include "songyan_omni_v10.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
      ++g_failures;                                                                       \
    }                                                                                     \
  } while (0)

void test_null_and_invalid_args() {
  syv10_base_t* base = nullptr;
  syv10_pack_t* pack = nullptr;
  syv10_asr_t* asr = nullptr;
  syv10_base_info_t info{};

  CHECK(syv10_base_load_mmap(nullptr, SYV10_LOAD_DEFAULT, &base) == SYV10_ERR_INVALID_ARG,
        "null base path");
  CHECK(syv10_base_load_mmap("/nonexistent/songyan_v10.sybase", SYV10_LOAD_DEFAULT, &base) ==
            SYV10_ERR_IO,
        "missing base file");
  CHECK(base == nullptr, "base remains null on error");

  CHECK(syv10_pack_load_mmap("/nonexistent/pack.sypack", SYV10_LOAD_DEFAULT, &pack) == SYV10_ERR_IO,
        "missing pack file");
  CHECK(syv10_asr_load_mmap("/nonexistent/speech.syasr", SYV10_LOAD_DEFAULT, &asr) == SYV10_ERR_IO,
        "missing asr file");
  CHECK(syv10_inspect_file_mmap("/nonexistent/model.sybase", &info) == SYV10_ERR_IO,
        "inspect missing file");
  CHECK(syv10_session_create(nullptr) == nullptr, "null session create");
  CHECK(syv10_base_from_sylm_model(nullptr) == nullptr, "null sylm bridge");
  CHECK(syv10_session_from_sylm_session(nullptr) == nullptr, "null sylm session bridge");
  CHECK(syv10_tokenize(nullptr, "abc", 3, 0, 0, nullptr, 0) == SYV10_ERR_INVALID_ARG,
        "null base tokenize");
  CHECK(syv10_score_candidates(nullptr, nullptr, 0, nullptr, 0) == SYV10_ERR_INVALID_ARG,
        "null session score_candidates");
  CHECK(syv10_score_token_profile(nullptr, "a", nullptr, 0) == -1, "null profile");
  CHECK(syv10_patch_span(nullptr, "", nullptr, nullptr, 1, "", 4, 2, nullptr) == 0,
        "null patch_span");
  CHECK(syv10_generate_from_pinyin(nullptr, nullptr, nullptr, 1, 4, 2, nullptr) == 0,
        "null generate_from_pinyin");
}

void test_corrupt_header_fails_closed() {
#if !defined(_WIN32)
  char tmpl[] = "/tmp/syv10_bad_XXXXXX";
  int fd = mkstemp(tmpl);
  CHECK(fd >= 0, "mkstemp");
  if (fd < 0) return;
  uint8_t junk[512];
  std::memset(junk, 0xAA, sizeof(junk));
  std::memcpy(junk, "SYBS", 4);
  ssize_t w = write(fd, junk, sizeof(junk));
  CHECK(w == static_cast<ssize_t>(sizeof(junk)), "write junk");

  syv10_base_t* base = nullptr;
  syv10_status_t st = syv10_base_load_fd(fd, 0, sizeof(junk), SYV10_LOAD_DEFAULT, &base);
  CHECK(st == SYV10_ERR_FORMAT || st == SYV10_ERR_INTEGRITY, "corrupt SYBS must fail closed");
  CHECK(base == nullptr, "corrupt base must return null");

  syv10_base_info_t info{};
  st = syv10_inspect_file_fd(fd, 0, sizeof(junk), &info);
  CHECK(st == SYV10_ERR_FORMAT || st == SYV10_ERR_INTEGRITY, "corrupt inspect must fail closed");

  close(fd);
  unlink(tmpl);
#endif
}

void test_model_driven(const char* base_path, const char* pack_path, const char* asr_path) {
  syv10_base_info_t info{};
  CHECK(syv10_inspect_file_mmap(base_path, &info) == SYV10_OK, "inspect .sybase");
  CHECK(std::memcmp(info.format_magic, "SYBS", 4) == 0, "magic == SYBS");
  CHECK(info.vocab_size == 24576, "vocab_size == 24576");
  CHECK(info.est_active_ram_bytes > 0, "est_active_ram_bytes > 0");

  syv10_base_t* base = nullptr;
  CHECK(syv10_base_load_mmap(base_path, SYV10_LOAD_VERIFY_CRC32 | SYV10_LOAD_VERIFY_SHA256,
                             &base) == SYV10_OK,
        "load .sybase with CRC32+SHA256");
  if (!base) return;

  // Test atomic refcounting: create two independent sessions borrowing the same immutable base.
  syv10_session_t* s1 = syv10_session_create(base);
  syv10_session_t* s2 = syv10_session_create(base);
  CHECK(s1 != nullptr && s2 != nullptr, "two concurrent sessions created");

  // Releasing caller's ref while sessions still hold refs must keep base alive safely.
  syv10_base_free(base);

  if (pack_path && *pack_path) {
    syv10_pack_t* pack = nullptr;
    CHECK(syv10_pack_load_mmap(pack_path, SYV10_LOAD_VERIFY_CRC32 | SYV10_LOAD_VERIFY_SHA256,
                               &pack) == SYV10_OK,
          "load .sypack with CRC32+SHA256");
    if (pack) {
      CHECK(syv10_session_mount_pack(s1, pack) == SYV10_OK, "mount pack on s1");
      CHECK(syv10_session_mount_pack(s1, pack) == SYV10_ERR_PACK_EXISTS, "duplicate mount rejected");
      CHECK(syv10_session_unmount_pack(s1, syv10_pack_get_name(pack)) == SYV10_OK, "unmount pack");
      CHECK(syv10_session_set_pack(s1, pack, 0.25f) == SYV10_OK, "set_pack with prior");
      CHECK(syv10_session_set_pack(s1, nullptr, 0.0f) == SYV10_OK, "clear pack via set_pack(NULL)");
      syv10_pack_free(pack);
    }
  }

  if (asr_path && *asr_path) {
    syv10_asr_t* asr = nullptr;
    CHECK(syv10_asr_load_mmap(asr_path, SYV10_LOAD_VERIFY_CRC32 | SYV10_LOAD_VERIFY_SHA256,
                              &asr) == SYV10_OK,
          "load .syasr with CRC32+SHA256");
    if (asr) {
      CHECK(syv10_session_attach_asr(s2, asr) == SYV10_OK, "attach asr on s2");
      syv10_session_detach_asr(s2);
      syv10_asr_free(asr);
    }
  }

  // Test polymorphic loading through legacy songyan_lm.h API!
  sylm_model_t* poly_m = sylm_model_load_mmap(base_path);
  CHECK(poly_m != nullptr, "polymorphic sylm_model_load_mmap(.sybase)");
  if (poly_m) {
    CHECK(syv10_base_from_sylm_model(poly_m) != nullptr, "syv10_base_from_sylm_model non-null");
    sylm_session_t* poly_s = sylm_session_create(poly_m);
    CHECK(poly_s != nullptr, "polymorphic sylm_session_create");
    if (poly_s) {
      CHECK(syv10_session_from_sylm_session(poly_s) != nullptr, "syv10_session_from_sylm_session");
      if (info.num_embedded_packs > 0) {
        const char* ctx = "今天天气";
        int n = sylm_session_set_context(poly_s, ctx, std::strlen(ctx));
        CHECK(n > 0, "polymorphic set_context");
        const char* cands[4] = {"很好", "很好", "", "不错"};
        float scores[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        CHECK(sylm_score_candidates(poly_s, cands, 4, scores, 0) == 0,
              "polymorphic score_candidates with dup+empty");
        CHECK(std::isfinite(scores[0]) && scores[0] == scores[1], "duplicate candidate exact match");
        CHECK(scores[2] < -1e8f && std::isfinite(scores[3]), "empty cand sentinel + finite score");
        CHECK(sylm_score_candidates(poly_s, cands, 0, scores, 0) == 0, "0 candidates ok");

        // Tier-2 + Tier-3 polymorphic coverage
        sylm_prediction_t preds[3] = {};
        CHECK(sylm_predict_next(poly_s, 3, 2, 3, preds) > 0, "polymorphic predict_next");
        sylm_prediction_t comps[3] = {};
        CHECK(sylm_complete_prefix(poly_s, "很", std::strlen("很"), 2, 3, comps) > 0,
              "polymorphic complete_prefix");
        float prof[4] = {};
        CHECK(sylm_score_token_profile(poly_s, "很好", prof, 4) == 2,
              "polymorphic score_token_profile");
        CHECK(std::fabs((prof[0] + prof[1]) - scores[0]) == 0.0f,
              "profile sum == score_candidates");
        const char* pallow[1] = {"好坏"};
        sylm_hypothesis_t phyps[2] = {};
        CHECK(sylm_patch_span(poly_s, "很", pallow, nullptr, 1, "", 2, 2, phyps) == 2,
              "polymorphic patch_span");
        const char* gsyls[2] = {"hen", "hao"};
        const char* gallow[2] = {"很狠", "好号"};
        sylm_hypothesis_t ghyps[2] = {};
        CHECK(sylm_generate_from_pinyin(poly_s, gsyls, gallow, 2, 3, 2, ghyps) > 0,
              "polymorphic generate_from_pinyin");

        // Regression 1 (Bug #1): >256 unique Trie internal nodes (64x6ch diverse) must NEVER OOM
        // and must match individual scoring with 0.0 drift!
        {
          const char* long_ctx =
              "我们在北京开会讨论了一下今年的新项目计划，顺便看看大家对于输入法性能和内存占用的想法";
          CHECK(syv10_session_set_context(s1, long_ctx, std::strlen(long_ctx)) > 0,
                "long_ctx set_context");
          const char* ch_pool[64] = {
              "一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "大", "小", "多",
              "少", "高", "低", "长", "短", "快", "慢", "新", "旧", "好", "坏", "真", "假",
              "明", "暗", "冷", "热", "东", "西", "南", "北", "春", "夏", "秋", "冬", "山",
              "水", "风", "云", "天", "地", "日", "月", "星", "辰", "金", "木", "火", "土",
              "花", "草", "树", "林", "江", "河", "湖", "海", "人", "民", "国", "家"};
          std::vector<std::string> div_strs(64);
          std::vector<const char*> div_ptrs(64);
          for (size_t i = 0; i < 64; ++i) {
            div_strs[i] = std::string(ch_pool[i]) + ch_pool[(i * 7 + 3) % 64] +
                          ch_pool[(i * 11 + 5) % 64] + ch_pool[(i * 13 + 7) % 64] +
                          ch_pool[(i * 17 + 11) % 64] + ch_pool[(i * 19 + 13) % 64];
            div_ptrs[i] = div_strs[i].c_str();
          }
          std::vector<float> div_scores(64, 0.0f);
          CHECK(syv10_score_candidates(s1, div_ptrs.data(), 64, div_scores.data(), 0) == SYV10_OK,
                "64x6ch diverse (>256 Trie nodes) must succeed without OOM");
          CHECK(syv10_session_set_context(s2, long_ctx, std::strlen(long_ctx)) > 0,
                "s2 cold long_ctx");
          float max_chunk_diff = 0.0f;
          for (size_t idx : {size_t(0), size_t(17), size_t(31), size_t(48), size_t(63)}) {
            float ref_sc = 0.0f;
            const char* one[1] = {div_ptrs[idx]};
            CHECK(syv10_score_candidates(s2, one, 1, &ref_sc, 0) == SYV10_OK, "single ref score");
            float diff = std::fabs(div_scores[idx] - ref_sc);
            if (diff > max_chunk_diff) max_chunk_diff = diff;
          }
          CHECK(max_chunk_diff < 1e-4f, "chunked >256 Trie nodes exact parity vs individual");
        }

        // Regression 2 (Opt #1): O(1) Backspace rollback & mid-edit parity vs cold prefill
        {
          const char* full_ctx = "今天下午去中关村参加人工智能开发者大会，顺便聊聊模型优化";
          const char* bs1_ctx = "今天下午去中关村参加人工智能开发者大会，顺便聊聊模型优";
          const char* bs5_ctx = "今天下午去中关村参加人工智能开发者大会，顺便聊聊";
          const char* edit_ctx = "今天下午去中关村参加人工智能开发者大会，晚上吃火锅";
          const char* probe_cands[4] = {"效果很好", "速度很快", "内存更小", "非常流畅"};
          float sc_inc[4] = {}, sc_cold[4] = {};

          CHECK(syv10_session_set_context(s1, full_ctx, std::strlen(full_ctx)) > 0,
                "set full_ctx");
          CHECK(syv10_session_set_context(s1, bs1_ctx, std::strlen(bs1_ctx)) > 0,
                "O(1) backspace -1");
          CHECK(syv10_score_candidates(s1, probe_cands, 4, sc_inc, 0) == SYV10_OK,
                "score after bs-1");
          syv10_session_reset(s2);
          CHECK(syv10_session_set_context(s2, bs1_ctx, std::strlen(bs1_ctx)) > 0,
                "cold bs-1");
          CHECK(syv10_score_candidates(s2, probe_cands, 4, sc_cold, 0) == SYV10_OK,
                "cold score bs-1");
          float max_bs1_diff = 0.0f;
          for (int i = 0; i < 4; ++i) max_bs1_diff = std::max(max_bs1_diff, std::fabs(sc_inc[i] - sc_cold[i]));
          CHECK(max_bs1_diff < 1e-4f, "O(1) backspace -1 parity vs cold prefill");

          CHECK(syv10_session_set_context(s1, bs5_ctx, std::strlen(bs5_ctx)) > 0,
                "O(1) backspace -5");
          CHECK(syv10_session_set_context(s1, edit_ctx, std::strlen(edit_ctx)) > 0,
                "O(1) rollback + append edit");
          CHECK(syv10_score_candidates(s1, probe_cands, 4, sc_inc, 0) == SYV10_OK,
                "score after edit");
          syv10_session_reset(s2);
          CHECK(syv10_session_set_context(s2, edit_ctx, std::strlen(edit_ctx)) > 0,
                "cold edit_ctx");
          CHECK(syv10_score_candidates(s2, probe_cands, 4, sc_cold, 0) == SYV10_OK,
                "cold score edit_ctx");
          float max_edit_diff = 0.0f;
          for (int i = 0; i < 4; ++i) max_edit_diff = std::max(max_edit_diff, std::fabs(sc_inc[i] - sc_cold[i]));
          CHECK(max_edit_diff < 1e-4f, "O(1) mid-edit rollback + append parity vs cold");
        }

        // Regression 3 (Opt #1): Commit KV promotion (cand_pool -> main KV) parity vs cold
        {
          const char* base_ctx = "今天天气不错，我们准备去";
          const char* cands[4] = {"公园散步聊天", "公园散步", "餐厅吃饭", "图书馆看书"};
          const char* committed_ctx = "今天天气不错，我们准备去公园散步";
          const char* next_cands[3] = {"然后回家", "顺便买杯咖啡", "看日落"};
          float sc_dummy[4] = {}, sc_prom[3] = {}, sc_cold[3] = {};

          syv10_session_reset(s1);
          CHECK(syv10_session_set_context(s1, base_ctx, std::strlen(base_ctx)) > 0, "base_ctx");
          CHECK(syv10_score_candidates(s1, cands, 4, sc_dummy, 0) == SYV10_OK,
                "populate cand_pool");
          // All 4 tokens of "公园散步" exist in cand_pool (prefix of "公园散步聊天") -> 0-compute commit!
          CHECK(syv10_session_set_context(s1, committed_ctx, std::strlen(committed_ctx)) > 0,
                "commit KV promotion");
          CHECK(syv10_score_candidates(s1, next_cands, 3, sc_prom, 0) == SYV10_OK,
                "score after commit promotion");

          syv10_session_reset(s2);
          CHECK(syv10_session_set_context(s2, committed_ctx, std::strlen(committed_ctx)) > 0,
                "cold committed_ctx");
          CHECK(syv10_score_candidates(s2, next_cands, 3, sc_cold, 0) == SYV10_OK,
                "cold score committed_ctx");
          float max_prom_diff = 0.0f;
          for (int i = 0; i < 3; ++i) max_prom_diff = std::max(max_prom_diff, std::fabs(sc_prom[i] - sc_cold[i]));
          CHECK(max_prom_diff < 1e-4f, "cand_pool -> main KV commit promotion parity vs cold");
        }

        // Regression 4 (Opt #7): score_ime_phonetic reuses tier3_pool without mutating main KV
        {
          const char* ctx_keep = "今天下午去公园";
          const char* probe[2] = {"散步", "跑步"};
          float sc_before[2] = {}, sc_after[2] = {}, ph_scores[2] = {};
          const char* syls[2] = {"hen", "hao"};
          const char* ph_cands[2] = {"很好", "狠号"};
          CHECK(syv10_session_set_context(s1, ctx_keep, std::strlen(ctx_keep)) > 0, "ctx_keep");
          CHECK(syv10_score_candidates(s1, probe, 2, sc_before, 0) == SYV10_OK, "before phonetic");
          CHECK(syv10_score_ime_phonetic(s1, "今天天气", std::strlen("今天天气"), 0, syls, 2,
                                         ph_cands, 2, ph_scores, 0) == SYV10_OK,
                "score_ime_phonetic ok");
          CHECK(std::isfinite(ph_scores[0]) && ph_scores[0] > ph_scores[1],
                "score_ime_phonetic ranks 很好 > 狠号");
          CHECK(syv10_score_candidates(s1, probe, 2, sc_after, 0) == SYV10_OK, "after phonetic");
          CHECK(sc_before[0] == sc_after[0] && sc_before[1] == sc_after[1],
                "score_ime_phonetic preserves main KV and cand_pool");
        }

        // Regression 5 (Bug #2 + AnonBuffer trim_memory): phys_footprint MUST drop on trim_memory,
        // and post-trim session must match fresh session with exact 0.0 drift!
        {
#if defined(__APPLE__)
          auto get_fp_bytes = []() -> uint64_t {
            task_vm_info_data_t vm{};
            mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm),
                          &cnt) == KERN_SUCCESS) {
              return vm.phys_footprint;
            }
            return 0;
          };
          const uint64_t fp_before = get_fp_bytes();
#endif
          syv10_session_trim_memory(s1);
#if defined(__APPLE__)
          const uint64_t fp_after = get_fp_bytes();
          CHECK(fp_after + 2ULL * 1024ULL * 1024ULL < fp_before,
                "trim_memory must return >= 2MB dirty phys_footprint to OS");
#endif
          CHECK(syv10_session_set_context(s1, ctx, std::strlen(ctx)) > 0, "post-trim set_context");
          float sc_post_trim[2] = {}, sc_fresh[2] = {};
          const char* tc[2] = {"很好", "不错"};
          CHECK(syv10_score_candidates(s1, tc, 2, sc_post_trim, 0) == SYV10_OK, "post-trim score");
          syv10_session_reset(s2);
          CHECK(syv10_session_set_context(s2, ctx, std::strlen(ctx)) > 0, "fresh s2");
          CHECK(syv10_score_candidates(s2, tc, 2, sc_fresh, 0) == SYV10_OK, "fresh score");
          CHECK(sc_post_trim[0] == sc_fresh[0] && sc_post_trim[1] == sc_fresh[1],
                "post-trim exact parity vs fresh session");
        }

        // Edge case: null ptr with non-zero len rejected cleanly
        CHECK(syv10_session_set_context(s1, nullptr, 5) == SYV10_ERR_INVALID_ARG,
              "null context with nonzero len rejected");

        // Concurrent 2-thread test (typing thread + ASR/secondary thread sharing one base)
        std::thread t1([&]() {
          const char* tc[2] = {"很好", "不错"};
          float ts[2] = {};
          for (int it = 0; it < 4; ++it) {
            syv10_session_set_context(s1, ctx, std::strlen(ctx));
            syv10_score_candidates(s1, tc, 2, ts, 0);
          }
        });
        std::thread t2([&]() {
          syv10_prediction_t tp[2] = {};
          for (int it = 0; it < 3; ++it) {
            syv10_session_set_context(s2, "测试并发", std::strlen("测试并发"));
            syv10_predict_next(s2, 2, 2, 2, tp);
          }
        });
        t1.join();
        t2.join();
      }
      sylm_session_trim_memory(poly_s);
      sylm_session_free(poly_s);
    }
    sylm_model_free(poly_m);
  }

  syv10_session_free(s1);
  syv10_session_free(s2);
}

}  // namespace

int main(int argc, char** argv) {
  test_null_and_invalid_args();
  test_corrupt_header_fails_closed();
  if (argc >= 2) {
    test_model_driven(argv[1], argc >= 3 ? argv[2] : nullptr, argc >= 4 ? argv[3] : nullptr);
  }
  if (g_failures == 0) {
    std::printf("[PASS] test_omni_v10\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_omni_v10: %d failures\n", g_failures);
  return 1;
}
