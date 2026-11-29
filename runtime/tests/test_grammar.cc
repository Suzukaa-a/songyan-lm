#include "songyan_grammar.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <iostream>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: test_grammar <path/to/model.sygr>\n";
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

  // 2. Throughput benchmark (100k queries)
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
