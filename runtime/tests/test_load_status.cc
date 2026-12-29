// Unit tests for structured model and grammar load status codes.
// Generates synthetic temporary .sylm and .sygr files so it runs without external model assets.

#include "songyan_grammar.h"
#include "songyan_lm.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_EQ(actual, expected)                                                               \
  do {                                                                                           \
    const auto _a = (actual);                                                                    \
    const auto _e = (expected);                                                                  \
    if (_a != _e) {                                                                              \
      std::fprintf(stderr, "%s:%d: CHECK_EQ failed: %s (%d) != %s (%d)\n", __FILE__, __LINE__,   \
                   #actual, static_cast<int>(_a), #expected, static_cast<int>(_e));              \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);              \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

struct SylmHeader {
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
#pragma pack(pop)

static_assert(sizeof(SygrHeader) == 104, "SygrHeader must be 104 bytes");

size_t AlignUp64(size_t n) { return (n + 63u) & ~size_t{63u}; }

void WriteBytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

std::vector<uint8_t> BuildMinimalValidSylm() {
  constexpr uint32_t kVocab = 260;
  constexpr uint32_t kDModel = 4;
  constexpr uint32_t kLayers = 1;
  constexpr uint32_t kHeads = 2;
  constexpr uint32_t kKvHeads = 2;
  constexpr uint32_t kDff = 4;
  constexpr uint32_t kMaxSeq = 16;

  const size_t tok_offset = 128;
  const size_t tok_size = kVocab * sizeof(uint16_t);
  const size_t weights_offset = AlignUp64(tok_offset + tok_size);

  size_t woff = weights_offset;
  auto reserve = [&](size_t bytes) {
    woff = AlignUp64(woff);
    woff += bytes;
  };
  auto reserve_q8 = [&](uint32_t rows, uint32_t cols) {
    reserve(static_cast<size_t>(rows) * cols);
    reserve(static_cast<size_t>(rows) * sizeof(float));
  };

  // tok_emb
  reserve_q8(kVocab, kDModel);
  // 1 layer (INT8, v1)
  reserve(kDModel * sizeof(float));  // attn_norm
  reserve_q8(kDModel, kDModel);      // wq
  reserve_q8(kDModel, kDModel);      // wk
  reserve_q8(kDModel, kDModel);      // wv
  reserve_q8(kDModel, kDModel);      // wo
  reserve(kDModel * sizeof(float));  // ffn_norm
  reserve_q8(kDff, kDModel);         // w_gate
  reserve_q8(kDff, kDModel);         // w_up
  reserve_q8(kDModel, kDff);         // w_down
  // final_norm
  reserve(kDModel * sizeof(float));

  std::vector<uint8_t> buf(woff, 0);
  SylmHeader h{};
  std::memcpy(h.magic, "SYLM", 4);
  h.version = 1;
  h.vocab_size = kVocab;
  h.d_model = kDModel;
  h.n_layers = kLayers;
  h.n_heads = kHeads;
  h.n_kv_heads = kKvHeads;
  h.d_ff = kDff;
  h.max_seq_len = kMaxSeq;
  h.flags = 0;
  h.rope_theta = 10000.0f;
  h.rms_norm_eps = 1e-5f;
  h.tok_offset = tok_offset;
  h.tok_size = tok_size;
  h.weights_offset = weights_offset;
  std::memcpy(buf.data(), &h, sizeof(h));
  return buf;
}

std::vector<uint8_t> BuildMinimalValidSygr() {
  std::vector<uint8_t> buf(sizeof(SygrHeader), 0);
  SygrHeader h{};
  h.magic = 0x52475953u;  // "SYGR"
  h.version = 1;
  h.max_order = 4;
  h.flags = 0;
  h.default_unigram_lp = -14.0f;
  h.rear_penalty = -1.0f;
  std::memcpy(buf.data(), &h, sizeof(h));
  return buf;
}

void TestSylmStatuses(const std::filesystem::path& dir) {
  sylm_load_status_t st = SYLM_LOAD_OK;

  // 1. Null / empty path -> NOT_CONFIGURED
  CHECK(sylm_model_load_mmap_ex(nullptr, &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_NOT_CONFIGURED);
  CHECK(sylm_model_load_mmap_ex("", &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_NOT_CONFIGURED);

  // 2. Missing file -> FILE_NOT_FOUND
  const auto missing = dir / "does_not_exist.sylm";
  CHECK(sylm_model_load_mmap_ex(missing.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_FILE_NOT_FOUND);

  // 3. Directory path -> IO_OR_MMAP_FAILED
  CHECK(sylm_model_load_mmap_ex(dir.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_IO_OR_MMAP_FAILED);

  // 4. Truncated header (< 128 bytes) -> INVALID_HEADER_OR_CORRUPT
  const auto short_file = dir / "short.sylm";
  WriteBytes(short_file, std::vector<uint8_t>(32, 0));
  CHECK(sylm_model_load_mmap_ex(short_file.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 5. Corrupt magic -> INVALID_HEADER_OR_CORRUPT
  auto bad_magic_bytes = BuildMinimalValidSylm();
  bad_magic_bytes[0] = 'X';
  const auto bad_magic = dir / "bad_magic.sylm";
  WriteBytes(bad_magic, bad_magic_bytes);
  CHECK(sylm_model_load_mmap_ex(bad_magic.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 6. Unsupported version -> UNSUPPORTED_VERSION
  auto bad_ver_bytes = BuildMinimalValidSylm();
  SylmHeader h{};
  std::memcpy(&h, bad_ver_bytes.data(), sizeof(h));
  h.version = 99;
  std::memcpy(bad_ver_bytes.data(), &h, sizeof(h));
  const auto bad_ver = dir / "bad_version.sylm";
  WriteBytes(bad_ver, bad_ver_bytes);
  CHECK(sylm_model_load_mmap_ex(bad_ver.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_UNSUPPORTED_VERSION);

  // 7. Truncated weight table -> INVALID_HEADER_OR_CORRUPT
  auto trunc_bytes = BuildMinimalValidSylm();
  trunc_bytes.resize(trunc_bytes.size() - 64);
  const auto trunc_file = dir / "truncated.sylm";
  WriteBytes(trunc_file, trunc_bytes);
  CHECK(sylm_model_load_mmap_ex(trunc_file.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 8. Valid minimal model + session creation -> OK
  const auto valid_bytes = BuildMinimalValidSylm();
  const auto valid_file = dir / "valid.sylm";
  WriteBytes(valid_file, valid_bytes);
  sylm_model_t* m = sylm_model_load_mmap_ex(valid_file.string().c_str(), &st);
  CHECK(m != nullptr);
  CHECK_EQ(st, SYLM_LOAD_OK);
  sylm_session_t* s = sylm_session_create_ex(m, &st);
  CHECK(s != nullptr);
  CHECK_EQ(st, SYLM_LOAD_OK);
  sylm_session_free(s);
  sylm_model_free(m);

  // 9. Session creation failure on null model -> INVALID_HEADER_OR_CORRUPT
  CHECK(sylm_session_create_ex(nullptr, &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);
}

void TestSygrStatuses(const std::filesystem::path& dir) {
  sylm_load_status_t st = SYLM_LOAD_OK;

  // 1. Null / empty path -> NOT_CONFIGURED
  CHECK(sygr_model_load_mmap_ex(nullptr, &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_NOT_CONFIGURED);
  CHECK(sygr_model_load_mmap_ex("", &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_NOT_CONFIGURED);

  // 2. Missing file -> FILE_NOT_FOUND
  const auto missing = dir / "does_not_exist.sygr";
  CHECK(sygr_model_load_mmap_ex(missing.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_FILE_NOT_FOUND);

  // 3. Directory path -> IO_OR_MMAP_FAILED
  CHECK(sygr_model_load_mmap_ex(dir.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_IO_OR_MMAP_FAILED);

  // 4. Truncated header -> INVALID_HEADER_OR_CORRUPT
  const auto short_file = dir / "short.sygr";
  WriteBytes(short_file, std::vector<uint8_t>(16, 0));
  CHECK(sygr_model_load_mmap_ex(short_file.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 5. Corrupt magic -> INVALID_HEADER_OR_CORRUPT
  auto bad_magic_bytes = BuildMinimalValidSygr();
  bad_magic_bytes[0] = 'Z';
  const auto bad_magic = dir / "bad_magic.sygr";
  WriteBytes(bad_magic, bad_magic_bytes);
  CHECK(sygr_model_load_mmap_ex(bad_magic.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 6. Unsupported version -> UNSUPPORTED_VERSION
  auto bad_ver_bytes = BuildMinimalValidSygr();
  SygrHeader h{};
  std::memcpy(&h, bad_ver_bytes.data(), sizeof(h));
  h.version = 7;
  std::memcpy(bad_ver_bytes.data(), &h, sizeof(h));
  const auto bad_ver = dir / "bad_version.sygr";
  WriteBytes(bad_ver, bad_ver_bytes);
  CHECK(sygr_model_load_mmap_ex(bad_ver.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_UNSUPPORTED_VERSION);

  // 7. Truncated table (non-zero count pointing past EOF) -> INVALID_HEADER_OR_CORRUPT
  auto trunc_bytes = BuildMinimalValidSygr();
  std::memcpy(&h, trunc_bytes.data(), sizeof(h));
  h.counts[0] = 10;
  h.table_offsets[0] = sizeof(SygrHeader);
  std::memcpy(trunc_bytes.data(), &h, sizeof(h));
  const auto trunc_file = dir / "trunc_table.sygr";
  WriteBytes(trunc_file, trunc_bytes);
  CHECK(sygr_model_load_mmap_ex(trunc_file.string().c_str(), &st) == nullptr);
  CHECK_EQ(st, SYLM_LOAD_INVALID_HEADER_OR_CORRUPT);

  // 8. Valid minimal grammar -> OK
  const auto valid_bytes = BuildMinimalValidSygr();
  const auto valid_file = dir / "valid.sygr";
  WriteBytes(valid_file, valid_bytes);
  SygrModel* g = sygr_model_load_mmap_ex(valid_file.string().c_str(), &st);
  CHECK(g != nullptr);
  CHECK_EQ(st, SYLM_LOAD_OK);
  sygr_model_free(g);
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  const fs::path tmp = fs::temp_directory_path() / "songyan_lm_test_load_status";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  fs::create_directories(tmp, ec);

  TestSylmStatuses(tmp);
  TestSygrStatuses(tmp);

  fs::remove_all(tmp, ec);

  if (g_failures > 0) {
    std::fprintf(stderr, "test_load_status: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_load_status: PASS\n");
  return 0;
}
