// Zero-dependency C++20 + ARM NEON (vdotq_s32) dual-mode inference runtime for SongyanLM.
// Supports both .sylm v1 (INT8) and .sylm v2 (Native QAT-INT4 group-32 + Causal Conv1d + QK-Norm).
// Designed for static linking into songyan-ios (RimeKit) and songyan-android (libsongyan_rime.so).

#include "songyan_lm.h"
#include "quantized_core.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

using namespace songyan::quant;
using songyan::QMatrix;

constexpr size_t kHeaderSize = 128;
constexpr size_t kAlign = 64;
constexpr uint32_t kBosId = 1;
constexpr uint32_t kByteOffset = 4;
constexpr uint32_t kBaseVocabStart = 260;

constexpr uint32_t kFlagUseConv1d = 1u << 1;
constexpr uint32_t kFlagUseQkNorm = 1u << 2;
constexpr uint32_t kFlagQuantInt4G32 = 1u << 3;
constexpr uint32_t kFlagUseValueResidual = 1u << 4;
constexpr uint32_t kFlagFp16Scales = 1u << 5;

inline size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

struct Header {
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

struct LayerWeights {
  const float* attn_norm = nullptr;
  const float* local_conv = nullptr;  // [d_model * conv_kernel] if kFlagUseConv1d
  QMatrix wq;
  QMatrix wk;
  QMatrix wv;
  QMatrix wo;
  const float* q_norm = nullptr;  // [head_dim] if kFlagUseQkNorm
  const float* k_norm = nullptr;  // [head_dim] if kFlagUseQkNorm
  float v_res_alpha = 0.0f;       // blend weight with layer-0 v0 if kFlagUseValueResidual && l > 0
  const float* ffn_norm = nullptr;
  QMatrix w_gate;
  QMatrix w_up;
  QMatrix w_down;
};

inline void fp32_to_fp16_vec(const float* src, uint16_t* dst, uint32_t n) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  __fp16* d16 = reinterpret_cast<__fp16*>(dst);
  uint32_t i = 0;
  for (; i + 8 <= n; i += 8) {
    float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
    float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
    vst1q_f16(d16 + i, vcombine_f16(lo, hi));
  }
  for (; i < n; ++i) d16[i] = static_cast<__fp16>(src[i]);
#else
  for (uint32_t i = 0; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
#endif
}

inline void rms_norm(const float* x, const float* w, float eps, uint32_t dim, float* out) {
  float ss = 0.0f;
#if defined(__aarch64__)
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 8 <= dim; i += 8) {
    float32x4_t v0 = vld1q_f32(x + i);
    float32x4_t v1 = vld1q_f32(x + i + 4);
    s0 = vfmaq_f32(s0, v0, v0);
    s1 = vfmaq_f32(s1, v1, v1);
  }
  ss = vaddvq_f32(vaddq_f32(s0, s1));
  for (; i < dim; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  float32x4_t vinv = vdupq_n_f32(inv);
  i = 0;
  for (; i + 8 <= dim; i += 8) {
    vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
  }
  for (; i < dim; ++i) out[i] = x[i] * inv * w[i];
#else
  for (uint32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
  float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
  for (uint32_t i = 0; i < dim; ++i) out[i] = x[i] * inv * w[i];
#endif
}

inline float dot_f32_f16(const float* q, const uint16_t* k16, uint32_t dim) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  const __fp16* k = reinterpret_cast<const __fp16*>(k16);
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  uint32_t d = 0;
  for (; d + 8 <= dim; d += 8) {
    float16x8_t kv = vld1q_f16(k + d);
    acc0 = vfmaq_f32(acc0, vld1q_f32(q + d), vcvt_f32_f16(vget_low_f16(kv)));
    acc1 = vfmaq_f32(acc1, vld1q_f32(q + d + 4), vcvt_f32_f16(vget_high_f16(kv)));
  }
  for (; d + 4 <= dim; d += 4) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(q + d), vcvt_f32_f16(vld1_f16(k + d)));
  }
  float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; d < dim; ++d) sum += q[d] * static_cast<float>(k[d]);
  return sum;
#else
  float dot = 0.0f;
  for (uint32_t d = 0; d < dim; ++d) dot += q[d] * fp16_to_fp32(k16[d]);
  return dot;
#endif
}

inline void axpy_f32_f16(float* oh, float w, const uint16_t* v16, uint32_t dim) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  const __fp16* v = reinterpret_cast<const __fp16*>(v16);
  float32x4_t wv = vdupq_n_f32(w);
  uint32_t d = 0;
  for (; d + 8 <= dim; d += 8) {
    float16x8_t vv = vld1q_f16(v + d);
    vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), wv, vcvt_f32_f16(vget_low_f16(vv))));
    vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), wv, vcvt_f32_f16(vget_high_f16(vv))));
  }
  for (; d + 4 <= dim; d += 4) {
    vst1q_f32(oh + d, vfmaq_f32(vld1q_f32(oh + d), wv, vcvt_f32_f16(vld1_f16(v + d))));
  }
  for (; d < dim; ++d) oh[d] += w * static_cast<float>(v[d]);
#else
  for (uint32_t d = 0; d < dim; ++d) oh[d] += w * fp16_to_fp32(v16[d]);
#endif
}

inline void apply_rope_vec(float* vec, uint32_t n_heads, uint32_t head_dim, const float* cos_row,
                           const float* sin_row) {
  uint32_t half = head_dim / 2;
  for (uint32_t h = 0; h < n_heads; ++h) {
    float* v = vec + h * head_dim;
    uint32_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= half; i += 4) {
      float32x4x2_t eo = vld2q_f32(v + 2 * i);
      float32x4_t c = vld1q_f32(cos_row + i);
      float32x4_t s = vld1q_f32(sin_row + i);
      float32x4x2_t out;
      out.val[0] = vfmsq_f32(vmulq_f32(eo.val[0], c), eo.val[1], s);
      out.val[1] = vfmaq_f32(vmulq_f32(eo.val[0], s), eo.val[1], c);
      vst2q_f32(v + 2 * i, out);
    }
#endif
    for (; i < half; ++i) {
      float e = v[2 * i];
      float o = v[2 * i + 1];
      float c = cos_row[i];
      float s = sin_row[i];
      v[2 * i] = e * c - o * s;
      v[2 * i + 1] = e * s + o * c;
    }
  }
}

// Each mapped token already has a 16-bit length in the file. Keep its
// text category beside that length without enlarging the token table.
enum class TokenKind : uint8_t { Text, Invalid, Punctuation, AsciiWord };

struct MappedToken {
  const char* data;
  uint16_t length;
  TokenKind kind;

  std::string_view bytes() const { return {data, length}; }
};

TokenKind classify_token(uint32_t tid, std::string_view s);

}  // namespace

struct sylm_model {
  void* mmap_ptr = nullptr;
  size_t mmap_size = 0;
  Header hdr{};
  uint32_t head_dim = 0;
  uint32_t kv_dim = 0;
  bool use_conv1d = false;
  bool use_qk_norm = false;
  bool use_int4 = false;
  bool use_value_residual = false;
  bool use_fp16_scales = false;

  QMatrix tok_emb;
  std::vector<LayerWeights> layers;
  const float* final_norm = nullptr;

  std::vector<float> rope_cos;
  std::vector<float> rope_sin;

  // Tokens live in the read-only model mapping for the entire session.
  std::vector<MappedToken> tokens;
  std::unordered_map<std::string_view, uint32_t> ascii_map;
  // The Chinese vocabulary is read-only. A sorted list of token IDs avoids
  // a heap allocation per character and keeps lookups on the mapped bytes.
  std::vector<uint32_t> unicode_ids;
  uint32_t unicode_id(std::string_view bytes) const {
    auto it = std::lower_bound(unicode_ids.begin(), unicode_ids.end(), bytes,
                               [&](uint32_t id, auto value) { return tokens[id].bytes() < value; });
    return it != unicode_ids.end() && tokens[*it].bytes() == bytes ? *it : 0;
  }

  size_t max_ascii_len = 1;

  ~sylm_model() {
#if defined(_WIN32)
    if (mmap_ptr) {
      UnmapViewOfFile(mmap_ptr);
    }
#else
    if (mmap_ptr && mmap_ptr != MAP_FAILED) {
      munmap(mmap_ptr, mmap_size);
    }
#endif
  }

  std::vector<uint32_t> encode(std::string_view text, bool add_bos) const {
    std::vector<uint32_t> out;
    out.reserve(text.size() / 2 + 2);
    if (add_bos) out.push_back(kBosId);

    const uint8_t* raw = reinterpret_cast<const uint8_t*>(text.data());
    size_t n = text.size();
    size_t i = 0;

    while (i < n) {
      uint8_t b0 = raw[i];
      if (b0 < 0x80) {
        size_t limit = std::min(max_ascii_len, n - i);
        bool matched = false;
        for (size_t l = limit; l >= 2; --l) {
          std::string_view key(reinterpret_cast<const char*>(raw + i), l);
          auto it = ascii_map.find(key);
          if (it != ascii_map.end()) {
            out.push_back(it->second);
            i += l;
            matched = true;
            break;
          }
        }
        if (!matched) {
          out.push_back(kByteOffset + b0);
          i += 1;
        }
      } else {
        size_t seq_len = 1;
        if ((b0 & 0xE0) == 0xC0) seq_len = 2;
        else if ((b0 & 0xF0) == 0xE0) seq_len = 3;
        else if ((b0 & 0xF8) == 0xF0) seq_len = 4;

        if (i + seq_len <= n) {
          std::string_view key(reinterpret_cast<const char*>(raw + i), seq_len);
          if (uint32_t id = unicode_id(key)) {
            out.push_back(id);
            i += seq_len;
            continue;
          }
        }
        out.push_back(kByteOffset + b0);
        i += 1;
      }
    }
    return out;
  }

  std::string decode(const std::vector<uint32_t>& ids) const {
    std::string s;
    for (uint32_t id : ids) {
      if (id >= kByteOffset && id < tokens.size()) {
        s.append(tokens[id].bytes());
      }
    }
    return s;
  }
};

// Big temporary buffers must go away when dictation borrows the keyboard's
// budget. Pages shared with long-lived UI objects otherwise stay dirty.
#if defined(__APPLE__)
template <class T>
struct WorkspaceAllocator {
  using value_type = T;
  static constexpr size_t kPageThreshold = 16 * 1024;
  WorkspaceAllocator() = default;
  template <class U>
  WorkspaceAllocator(const WorkspaceAllocator<U>&) noexcept {}

  T* allocate(size_t n) {
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    const size_t bytes = n * sizeof(T);
    if (bytes < kPageThreshold) return std::allocator<T>{}.allocate(n);
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return static_cast<T*>(p);
  }

  void deallocate(T* p, size_t n) noexcept {
    if (n * sizeof(T) < kPageThreshold) {
      std::allocator<T>{}.deallocate(p, n);
    } else {
      munmap(p, n * sizeof(T));
    }
  }

  bool operator==(const WorkspaceAllocator&) const noexcept = default;
};
template <class T>
using Workspace = std::vector<T, WorkspaceAllocator<T>>;
struct HistoryRelease {
  size_t count = 0;
  void operator()(uint16_t* p) const noexcept {
    WorkspaceAllocator<uint16_t>{}.deallocate(p, count);
  }
};
using HistoryRows = std::unique_ptr<uint16_t[], HistoryRelease>;
static HistoryRows history_rows(size_t count) {
  return HistoryRows(WorkspaceAllocator<uint16_t>{}.allocate(count), HistoryRelease{count});
}
#else
template <class T>
using Workspace = std::vector<T>;
using HistoryRows = std::unique_ptr<uint16_t[]>;
static HistoryRows history_rows(size_t count) {
  return std::make_unique_for_overwrite<uint16_t[]>(count);
}
#endif

struct sylm_session {
  const sylm_model* model = nullptr;
  sylm_cancel_fn should_cancel = nullptr;
  const void* cancel_data = nullptr;
  bool cancelled() const { return should_cancel && should_cancel(cancel_data); }

  // Prefill and trie expansion write every lane of a row before it can be read.
  // Touch only used rows so unused history and beam slots stay off the dirty-page budget.
  HistoryRows k_cache;
  HistoryRows v_cache;
  // A convolution reads just the two preceding rows. Keep two blocks so
  // ordinary backspaces reuse the prefix, even across a block boundary.
  static constexpr uint32_t kConvRows = 8;
  std::vector<HistoryRows> conv_hist;

  uint16_t* conv_row(uint32_t layer, uint32_t pos) {
    auto& block = conv_hist[pos / kConvRows];
    const auto& h = model->hdr;
    if (!block) block = history_rows(static_cast<size_t>(kConvRows) * h.n_layers * h.d_model);
    return block.get() + (static_cast<size_t>(layer) * kConvRows + pos % kConvRows) * h.d_model;
  }

  bool can_resume_conv(size_t pos) const {
    if (conv_hist.empty() || pos == 0) return true;
    return conv_hist[(pos - 1) / kConvRows] && (pos == 1 || conv_hist[(pos - 2) / kConvRows]);
  }

  void retain_conv_tail() {
    if (conv_hist.empty() || cached_ids.empty()) return;
    const size_t last = (cached_ids.size() - 1) / kConvRows;
    for (size_t i = 0; i < conv_hist.size(); ++i) {
      if (i + 1 < last || i > last) conv_hist[i].reset();
    }
  }
  std::vector<uint32_t> cached_ids;
  // A cancelled prefill leaves the shared prefix's KV intact but has no final hidden state.
  std::vector<uint32_t> interrupted_prefix;
  std::vector<float> last_hidden;

  std::vector<float> x;
  std::vector<float> xb;
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
  std::vector<float> v0;
  std::vector<float> attn_out;
  std::vector<float> attn_scores;
  std::vector<float> ffn_gate;
  std::vector<float> ffn_up;
  std::vector<float> logits;
  std::vector<int8_t> qx_scratch;

  // Lazily-allocated batch scratch buffers for multi-token prefill & prefix-trie reranking.
  // Released on sylm_session_trim_memory() so iOS Keyboard Extension peak RAM stays bounded.
  Workspace<float> b_x;
  Workspace<float> b_xb;
  Workspace<float> b_q;
  Workspace<float> b_k;
  Workspace<float> b_v;
  Workspace<float> b_v0;
  Workspace<float> b_attn;
  Workspace<float> b_gate;
  Workspace<float> b_up;
  Workspace<int8_t> b_qx;
  Workspace<int8_t> b_qx_pack;
  Workspace<float> b_xs;
  Workspace<uint16_t> b_conv;

  struct TrieNode {
    uint32_t token_id;
    uint32_t pos;
    int32_t parent;  // -1 => child of cached_ids[base_pos - 1]
  };

  // Persistent multi-step trie pool for zero-copy KV sharing across keystrokes and beam steps.
  struct BeamPool {
    uint32_t max_nodes = 0;
    std::vector<TrieNode> nodes;
    HistoryRows k_pool;     // [n_layers * max_nodes * kv_dim]
    HistoryRows v_pool;     // [n_layers * max_nodes * kv_dim]
    HistoryRows conv_pool;  // [n_layers * max_nodes * d_model] if use_conv1d

    void ensure_capacity(uint32_t need_nodes, uint32_t n_layers, uint32_t kv_dim, uint32_t d_model,
                         bool use_conv1d) {
      if (max_nodes >= need_nodes && k_pool) return;
      max_nodes = need_nodes;
      nodes.clear();
      nodes.reserve(max_nodes);
      k_pool = history_rows(
          static_cast<size_t>(n_layers) * max_nodes * kv_dim);
      v_pool = history_rows(
          static_cast<size_t>(n_layers) * max_nodes * kv_dim);
      if (use_conv1d) {
        conv_pool = history_rows(
            static_cast<size_t>(n_layers) * max_nodes * d_model);
      }
    }

    void release() {
      max_nodes = 0;
      std::vector<TrieNode>().swap(nodes);
      k_pool.reset();
      v_pool.reset();
      conv_pool.reset();
    }
  };

  // Cross-keystroke persistent candidate prefix-trie KV-cache (invalidated when context changes
  // and released on sylm_session_trim_memory() to keep iOS Jetsam RAM bounded).
  static constexpr uint32_t kMaxCandCacheNodes = 256;
  BeamPool cand_pool;
  std::unordered_map<uint64_t, int32_t> cand_edge_to_node;
  Workspace<float> cand_hiddens;
  bool cand_pool_valid = false;

  // Backspace can revisit an entire list after its KV rows have been evicted.
  // Only remember model scores. The decoder reapplies spelling and recency priors.
  static constexpr size_t kRecentBatches = 16;
  static constexpr size_t kRankedWords = 20;
  static constexpr size_t kBatchKeyLimit = 384;
  struct RankedBatch {
    std::vector<uint32_t> key;
    float scores[kRankedWords];
  };
  std::vector<RankedBatch> recent_batches;
  size_t next_batch = 0;

  // Persistent Tier-3 beam pool + incremental <PY> prefix KV-cache + exact-query result cache.
  BeamPool tier3_pool;
  std::vector<uint32_t> tier3_cached_prompt_ids;
  std::vector<uint32_t> tier3_last_prompt_ids;
  std::vector<std::vector<uint32_t>> tier3_last_allowed;
  int tier3_last_beam = 0;
  int tier3_last_topk = 0;
  std::vector<sylm_hypothesis_t> tier3_last_hyps;
  bool tier3_cache_valid = false;

  // Reusable small beam pool for post-commit prediction (predict_next_impl).
  BeamPool pred_pool;

  // The next stroke usually shares only a few paths with the previous one.
  // Keep their existing results, in topological order, and reuse dead rows
  // for new branches instead of filling the entire pool with old spellings.
  static constexpr uint32_t kWarmPrefixRows = 64;

  uint32_t compact_prefixes(uint32_t old_n, std::vector<std::vector<int32_t>>& paths) {
    bool live[kMaxCandCacheNodes]{};
    for (const auto& path : paths)
      for (int32_t id : path)
        if (id >= 0) live[id] = true;

    const auto& h = model->hdr;
    auto& pool = cand_pool;
    uint32_t next = 0;
    int32_t renumber[kMaxCandCacheNodes]{};
    cand_edge_to_node.clear();
    uint32_t kept = 0;
    for (uint32_t i = 0; i < pool.nodes.size(); ++i) {
      if (!live[i]) continue;
      auto node = pool.nodes[i];
      if (node.parent >= 0) node.parent = renumber[node.parent];
      const auto key = (static_cast<uint64_t>(node.parent + 1) << 32) | node.token_id;
      cand_edge_to_node.emplace(key, static_cast<int32_t>(next));
      renumber[i] = static_cast<int32_t>(next);
      pool.nodes[next] = node;
      if (i < old_n) {
        ++kept;
        if (i != next) {
          const auto move = [&](auto* rows, uint32_t width) {
            std::copy_n(rows + i * width, width, rows + next * width);
          };
          move(cand_hiddens.data(), h.d_model);
          for (uint32_t layer = 0; layer < h.n_layers; ++layer) {
            const size_t offset = static_cast<size_t>(layer) * pool.max_nodes;
            move(pool.k_pool.get() + offset * model->kv_dim, model->kv_dim);
            move(pool.v_pool.get() + offset * model->kv_dim, model->kv_dim);
            if (pool.conv_pool) move(pool.conv_pool.get() + offset * h.d_model, h.d_model);
          }
        }
      }
      ++next;
    }
    pool.nodes.resize(next);
    for (auto& path : paths)
      for (int32_t& id : path)
        if (id >= 0) id = renumber[id];
    return kept;
  }

  void invalidate_ephemeral_caches() {
    recent_batches.clear();
    next_batch = 0;
    cand_pool_valid = false;
    // A new context cannot reuse private branches from the old phrase.
    cand_pool.release();
    Workspace<float>().swap(cand_hiddens);
    cand_edge_to_node.clear();
    tier3_cache_valid = false;
    tier3_cached_prompt_ids.clear();
    tier3_last_prompt_ids.clear();
    tier3_last_allowed.clear();
    tier3_last_hyps.clear();
    tier3_last_beam = 0;
    tier3_last_topk = 0;
  }

  explicit sylm_session(const sylm_model* m) : model(m) {
    const auto& h = m->hdr;
    last_hidden.resize(h.d_model, 0.0f);
    x.resize(h.d_model);
    xb.resize(h.d_model);
    q.resize(h.d_model);
    k.resize(m->kv_dim);
    v.resize(m->kv_dim);
    v0.resize(m->kv_dim);
    attn_out.resize(h.d_model);
    attn_scores.resize(h.max_seq_len);
    ffn_gate.resize(h.d_ff);
    ffn_up.resize(h.d_ff);
    logits.resize(h.vocab_size);
    qx_scratch.resize(std::max(h.d_model, h.d_ff));
  }

  void ensure_caches() {
    const auto& h = model->hdr;
    if (!k_cache) {
      size_t kv_total = static_cast<size_t>(h.n_layers) * h.max_seq_len * model->kv_dim;
      k_cache = history_rows(kv_total);
      v_cache = history_rows(kv_total);
    }
    if (model->use_conv1d && conv_hist.empty()) {
      conv_hist.resize((h.max_seq_len + kConvRows - 1) / kConvRows);
    }
  }

  // Prefilling a sentence and appending one token must accumulate in the
  // same order. A different order can change quantization on the next layer.
  void attend_context(uint32_t l, uint32_t pos, const float* query, const float* k_row,
                      const float* v_row, float* out) {
    const auto& h = model->hdr;
    const uint32_t H = h.n_heads, KVH = h.n_kv_heads, HD = model->head_dim;
    const uint32_t n_rep = H / KVH;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
    // Head-major KV cache layout: [layer][kv_head][pos][head_dim] so attention streams contiguous
    // cache lines per head without jumping by KVD stride across other heads.
    const size_t head_stride = static_cast<size_t>(h.max_seq_len) * HD;
    const size_t layer_off = static_cast<size_t>(l) * KVH * head_stride;
    for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
      const size_t off = layer_off + static_cast<size_t>(kvh) * head_stride + static_cast<size_t>(pos) * HD;
      fp32_to_fp16_vec(k_row + static_cast<size_t>(kvh) * HD, k_cache.get() + off, HD);
      fp32_to_fp16_vec(v_row + static_cast<size_t>(kvh) * HD, v_cache.get() + off, HD);
    }

    std::fill_n(out, h.d_model, 0.0f);
    for (uint32_t head = 0; head < H; ++head) {
      const float* qh = query + head * HD;
      uint32_t kvh = head / n_rep;
      const uint16_t* k_head = k_cache.get() + layer_off + static_cast<size_t>(kvh) * head_stride;
      const uint16_t* v_head = v_cache.get() + layer_off + static_cast<size_t>(kvh) * head_stride;
      float max_s = -1e30f;
      for (uint32_t t = 0; t <= pos; ++t) {
        float sc = dot_f32_f16(qh, k_head + static_cast<size_t>(t) * HD, HD) * inv_sqrt_hd;
        attn_scores[t] = sc;
        if (sc > max_s) max_s = sc;
      }
      float sum_exp = 0.0f;
      for (uint32_t t = 0; t <= pos; ++t) {
        float e = std::exp(attn_scores[t] - max_s);
        attn_scores[t] = e;
        sum_exp += e;
      }
      float inv_sum = 1.0f / sum_exp;
      float* oh = out + head * HD;
      for (uint32_t t = 0; t <= pos; ++t) {
        float w = attn_scores[t] * inv_sum;
        axpy_f32_f16(oh, w, v_head + static_cast<size_t>(t) * HD, HD);
      }
    }
  }

  void step_token(uint32_t token_id, uint32_t pos, float* out_hidden) {
    ensure_caches();
    const auto& h = model->hdr;
    const uint32_t D = h.d_model;
    const uint32_t H = h.n_heads;
    const uint32_t KVH = h.n_kv_heads;
    const uint32_t HD = model->head_dim;
    const uint32_t KVD = model->kv_dim;

    // 1. Dequantize token embedding row (always INT8)
    const int8_t* erow = reinterpret_cast<const int8_t*>(model->tok_emb.data) +
                         static_cast<size_t>(token_id) * D;
    float escale = model->tok_emb.scales[token_id];
    for (uint32_t i = 0; i < D; ++i) x[i] = static_cast<float>(erow[i]) * escale;

    const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
    const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);

    // 2. Transformer layers
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      if (cancelled()) return;
      const auto& lw = model->layers[l];
      rms_norm(x.data(), lw.attn_norm, h.rms_norm_eps, D, xb.data());

      // Optional Causal Depthwise Conv1d (k=3) residual local n-gram mixer (FP16 history)
      if (model->use_conv1d) {
        uint16_t* cur_c = conv_row(l, pos);
        for (uint32_t d = 0; d < D; ++d) cur_c[d] = fp32_to_fp16(xb[d]);
        const uint16_t* prev1 = (pos >= 1) ? conv_row(l, pos - 1) : nullptr;
        const uint16_t* prev2 = (pos >= 2) ? conv_row(l, pos - 2) : nullptr;
        const float* cw = lw.local_conv;
        for (uint32_t d = 0; d < D; ++d) {
          float acc = cw[d * 3 + 2] * xb[d];
          if (prev1) acc += cw[d * 3 + 1] * fp16_to_fp32(prev1[d]);
          if (prev2) acc += cw[d * 3 + 0] * fp16_to_fp32(prev2[d]);
          xb[d] += acc;
        }
      }

      // Quantize xb ONCE and reuse across Wq, Wk, Wv.
      float xb_scale = 1.0f;
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
      xb_scale = quantize_act(xb.data(), qx_scratch.data(), D);
#endif
      matvec_q_prequant(lw.wq, xb.data(), qx_scratch.data(), xb_scale, q.data());
      matvec_q_prequant(lw.wk, xb.data(), qx_scratch.data(), xb_scale, k.data());
      matvec_q_prequant(lw.wv, xb.data(), qx_scratch.data(), xb_scale, v.data());

      if (model->use_value_residual) {
        if (l == 0) {
          std::memcpy(v0.data(), v.data(), KVD * sizeof(float));
        } else {
          float a = lw.v_res_alpha;
          float b = 1.0f - a;
          for (uint32_t i = 0; i < KVD; ++i) v[i] = b * v[i] + a * v0[i];
        }
      }

      if (model->use_qk_norm) {
        for (uint32_t head = 0; head < H; ++head) {
          rms_norm(q.data() + head * HD, lw.q_norm, h.rms_norm_eps, HD, q.data() + head * HD);
        }
        for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
          rms_norm(k.data() + kvh * HD, lw.k_norm, h.rms_norm_eps, HD, k.data() + kvh * HD);
        }
      }

      apply_rope_vec(q.data(), H, HD, cos_row, sin_row);
      apply_rope_vec(k.data(), KVH, HD, cos_row, sin_row);

      attend_context(l, pos, q.data(), k.data(), v.data(), attn_out.data());
      matvec_q(lw.wo, attn_out.data(), qx_scratch.data(), xb.data());
      for (uint32_t i = 0; i < D; ++i) x[i] += xb[i];

      rms_norm(x.data(), lw.ffn_norm, h.rms_norm_eps, D, xb.data());
      float ffn_scale = 1.0f;
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
      ffn_scale = quantize_act(xb.data(), qx_scratch.data(), D);
#endif
      matvec_q_prequant(lw.w_gate, xb.data(), qx_scratch.data(), ffn_scale, ffn_gate.data());
      matvec_q_prequant(lw.w_up, xb.data(), qx_scratch.data(), ffn_scale, ffn_up.data());
      for (uint32_t i = 0; i < h.d_ff; ++i) {
        float g = ffn_gate[i];
        ffn_gate[i] = (g / (1.0f + std::exp(-g))) * ffn_up[i];
      }
      matvec_q(lw.w_down, ffn_gate.data(), qx_scratch.data(), xb.data());
      for (uint32_t i = 0; i < D; ++i) x[i] += xb[i];
    }

    rms_norm(x.data(), model->final_norm, h.rms_norm_eps, D, out_hidden);
  }

  void prepare_batch(uint32_t N) {
    const uint32_t D = model->hdr.d_model, KVD = model->kv_dim, FF = model->hdr.d_ff;
    const uint32_t max_cols = std::max(D, FF);
    auto ensure_vec = [](auto& vec, size_t need) {
      if (vec.size() < need) vec.resize(need);
    };
    ensure_vec(b_x, static_cast<size_t>(N) * D);
    ensure_vec(b_xb, static_cast<size_t>(N) * D);
    ensure_vec(b_q, static_cast<size_t>(N) * D);
    ensure_vec(b_k, static_cast<size_t>(N) * KVD);
    ensure_vec(b_v, static_cast<size_t>(N) * KVD);
    if (model->use_value_residual) ensure_vec(b_v0, static_cast<size_t>(N) * KVD);
    ensure_vec(b_attn, static_cast<size_t>(N) * D);
    ensure_vec(b_gate, static_cast<size_t>(N) * FF);
    ensure_vec(b_up, static_cast<size_t>(N) * FF);
    ensure_vec(b_qx, static_cast<size_t>(N) * max_cols);
    ensure_vec(b_qx_pack, static_cast<size_t>(N) * max_cols);
    ensure_vec(b_xs, N);
  }

  void prefill(const uint32_t* ids, uint32_t N, uint32_t base_pos) {
    if (N == 0) return;
    ensure_caches();
    const auto& h = model->hdr;
    const uint32_t D = h.d_model;
    const uint32_t H = h.n_heads;
    const uint32_t KVH = h.n_kv_heads;
    const uint32_t HD = model->head_dim;
    const uint32_t KVD = model->kv_dim;
    const uint32_t FF = h.d_ff;

    prepare_batch(N);
    if (model->use_conv1d) b_conv.resize(3 * D);

    // Dequantize the input rows together for the linear context.
    for (uint32_t u = 0; u < N; ++u) {
      uint32_t tid = ids[u];
      const int8_t* erow =
          reinterpret_cast<const int8_t*>(model->tok_emb.data) + static_cast<size_t>(tid) * D;
      float escale = model->tok_emb.scales[tid];
      float* dst = b_x.data() + static_cast<size_t>(u) * D;
      for (uint32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(erow[i]) * escale;
    }

    // 2. Transformer layers
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      if (cancelled()) return;
      const auto& lw = model->layers[l];

      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.attn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }

      if (model->use_conv1d) {
        const uint32_t last_block = (base_pos + N - 1) / kConvRows;
        const float* cw = lw.local_conv;
        const uint16_t* prev1 = base_pos > 0 ? conv_row(l, base_pos - 1) : nullptr;
        const uint16_t* prev2 = base_pos > 1 ? conv_row(l, base_pos - 2) : nullptr;
        for (uint32_t u = 0; u < N; ++u) {
          const uint32_t pos = base_pos + u;
          auto* dst_xb = b_xb.data() + static_cast<size_t>(u) * D;
          // Earlier positions are only needed by the next two tokens here.
          auto* row = pos / kConvRows + 1 >= last_block
                          ? conv_row(l, pos)
                          : b_conv.data() + static_cast<size_t>(u % 3) * D;
          fp32_to_fp16_vec(dst_xb, row, D);
          for (uint32_t d = 0; d < D; ++d) {
            float acc = cw[d * 3 + 2] * dst_xb[d];
            if (prev1) acc += cw[d * 3 + 1] * fp16_to_fp32(prev1[d]);
            if (prev2) acc += cw[d * 3 + 0] * fp16_to_fp32(prev2[d]);
            dst_xb[d] += acc;
          }
          prev2 = prev1;
          prev1 = row;
        }
      }

      // Quantize b_xb ONCE and share across Wq, Wk, Wv
      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      project_qkv(lw, N);

      if (model->use_value_residual) {
        if (l == 0) {
          std::memcpy(b_v0.data(), b_v.data(), static_cast<size_t>(N) * KVD * sizeof(float));
        } else {
          float a = lw.v_res_alpha;
          float b_w = 1.0f - a;
          size_t tot = static_cast<size_t>(N) * KVD;
          for (size_t i = 0; i < tot; ++i) b_v[i] = b_w * b_v[i] + a * b_v0[i];
        }
      }

      for (uint32_t u = 0; u < N; ++u) {
        float* qu = b_q.data() + static_cast<size_t>(u) * D;
        float* ku = b_k.data() + static_cast<size_t>(u) * KVD;
        float* vu = b_v.data() + static_cast<size_t>(u) * KVD;
        if (model->use_qk_norm) {
          for (uint32_t head = 0; head < H; ++head) {
            rms_norm(qu + head * HD, lw.q_norm, h.rms_norm_eps, HD, qu + head * HD);
          }
          for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
            rms_norm(ku + kvh * HD, lw.k_norm, h.rms_norm_eps, HD, ku + kvh * HD);
          }
        }
        const uint32_t pos = base_pos + u;
        const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
        const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);
        apply_rope_vec(qu, H, HD, cos_row, sin_row);
        apply_rope_vec(ku, KVH, HD, cos_row, sin_row);

        attend_context(l, pos, qu, ku, vu, b_attn.data() + static_cast<size_t>(u) * D);
      }

      quantize_batch(b_attn.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.wo, b_attn.data(), b_qx.data(), b_xs.data(), N, b_xb.data(),
                              b_qx_pack.data());
      size_t tot_d = static_cast<size_t>(N) * D;
      for (size_t i = 0; i < tot_d; ++i) b_x[i] += b_xb[i];

      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.ffn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }
      // Quantize b_xb ONCE and share across W_gate and W_up
      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      swiglu(lw, N);
      quantize_batch(b_gate.data(), N, FF, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.w_down, b_gate.data(), b_qx.data(), b_xs.data(), N, b_xb.data(),
                              b_qx_pack.data());
      for (size_t i = 0; i < tot_d; ++i) b_x[i] += b_xb[i];
    }

    rms_norm(b_x.data() + static_cast<size_t>(N - 1) * D, model->final_norm,
             h.rms_norm_eps, D, last_hidden.data());
  }

  // Parents always precede children, so processing consecutive groups
  // bounds transient projection buffers without discarding shared prefixes.
  static constexpr uint32_t kBatchRows = 32;

  void step_pool_batch(BeamPool& pool, uint32_t start_idx, uint32_t N, uint32_t base_pos,
                       float* out_hiddens) {
    for (uint32_t off = 0; off < N; off += kBatchRows) {
      step_pool_chunk(pool, start_idx + off, std::min(kBatchRows, N - off), base_pos,
                      out_hiddens + static_cast<size_t>(off) * model->hdr.d_model);
      if (cancelled()) return;
    }
  }

  void swiglu(const LayerWeights& lw, uint32_t rows) {
    const auto& gate = lw.w_gate;
    const auto width = gate.rows;
    const auto activate = [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; ++i) {
        const float g = b_gate[i];
        b_gate[i] = (g / (1.0f + std::exp(-g))) * b_up[i];
      }
    };
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
    // The two projections share quantized inputs and have the same shape.
    // Let each worker finish both projections and activate its own channels
    // before the only synchronization point, ahead of down-projection.
    if (rows >= 2 && gate.is_int4 && gate.cols <= 4096 && width >= 128 &&
        2 * static_cast<uint64_t>(rows) * width * gate.cols >= kParallelQ4Work && cpu_has_i8mm()) {
      SylmThreadPool::instance().parallel_for_chunks((width + 1) / 2, 32,
          [&](uint32_t p0, uint32_t p1) {
            const uint32_t begin = 2 * p0, end = std::min(width, 2 * p1);
            matmul_q4_i8mm_range(gate, b_xb.data(), b_qx.data(), b_qx_pack.data(),
                                 b_xs.data(), rows, begin, end, b_gate.data());
            matmul_q4_i8mm_range(lw.w_up, b_xb.data(), b_qx.data(), b_qx_pack.data(),
                                 b_xs.data(), rows, begin, end, b_up.data());
            for (size_t offset = 0; offset < static_cast<size_t>(rows) * width; offset += width)
              activate(offset + begin, offset + end);
          });
      return;
    }
#endif
    matmul_q_batch_prequant(gate, b_xb.data(), b_qx.data(), b_xs.data(), rows, b_gate.data(),
                            b_qx_pack.data());
    matmul_q_batch_prequant(lw.w_up, b_xb.data(), b_qx.data(), b_xs.data(), rows, b_up.data(),
                            b_qx_pack.data());
    activate(0, static_cast<size_t>(rows) * width);
  }

  void project_qkv(const LayerWeights& lw, uint32_t rows) {
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
    const uint32_t dim = lw.wq.rows, kv_dim = lw.wk.rows;
    const auto width = dim + 2 * kv_dim;
    if (rows >= 2 && lw.wq.is_int4 && lw.wq.cols <= 4096 && !((dim | kv_dim) & 1u) &&
        static_cast<uint64_t>(rows) * width * lw.wq.cols >= kParallelQ4Work && cpu_has_i8mm()) {
      // Group Q, K and V into one row range without changing any of the buffers.
      SylmThreadPool::instance().parallel_for_chunks(width / 2, 32, [&](uint32_t p0, uint32_t p1) {
        const auto project = [&](const QMatrix& matrix, uint32_t offset, float* to) {
          const auto begin = std::max(offset, 2 * p0), end = std::min(offset + matrix.rows, 2 * p1);
          if (begin < end)
            matmul_q4_i8mm_range(matrix, b_xb.data(), b_qx.data(), b_qx_pack.data(), b_xs.data(),
                                 rows, begin - offset, end - offset, to);
        };
        project(lw.wq, 0, b_q.data());
        project(lw.wk, dim, b_k.data());
        project(lw.wv, dim + kv_dim, b_v.data());
      });
      return;
    }
#endif
    matmul_q_batch_prequant(lw.wq, b_xb.data(), b_qx.data(), b_xs.data(), rows, b_q.data(),
                            b_qx_pack.data());
    matmul_q_batch_prequant(lw.wk, b_xb.data(), b_qx.data(), b_xs.data(), rows, b_k.data(),
                            b_qx_pack.data());
    matmul_q_batch_prequant(lw.wv, b_xb.data(), b_qx.data(), b_xs.data(), rows, b_v.data(),
                            b_qx_pack.data());
  }

  void step_pool_chunk(BeamPool& pool, uint32_t start_idx, uint32_t N, uint32_t base_pos,
                       float* out_hiddens) {
    if (N == 0) return;
    ensure_caches();
    const auto& h = model->hdr;
    const uint32_t D = h.d_model;
    const uint32_t H = h.n_heads;
    const uint32_t KVH = h.n_kv_heads;
    const uint32_t HD = model->head_dim;
    const uint32_t KVD = model->kv_dim;
    const uint32_t FF = h.d_ff;
    const uint32_t n_rep = H / KVH;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
    const TrieNode* all_nodes = pool.nodes.data();

    prepare_batch(N);

    for (uint32_t u = 0; u < N; ++u) {
      uint32_t tid = all_nodes[start_idx + u].token_id;
      const int8_t* erow =
          reinterpret_cast<const int8_t*>(model->tok_emb.data) + static_cast<size_t>(tid) * D;
      float escale = model->tok_emb.scales[tid];
      float* dst = b_x.data() + static_cast<size_t>(u) * D;
      for (uint32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(erow[i]) * escale;
    }

    // Every layer follows the same candidate prefixes. Flatten them once
    // in causal order so each reduction matches incremental scoring.
    std::vector<uint32_t> ancestors;
    ancestors.reserve(h.max_seq_len);
    size_t offsets[kBatchRows + 1]{};
    size_t stride = 0;
    for (uint32_t u = 0; u < N; ++u) {
      for (int32_t cur = static_cast<int32_t>(start_idx + u); cur >= 0;
           cur = all_nodes[cur].parent) {
        ancestors.push_back(static_cast<uint32_t>(cur));
      }
      offsets[u + 1] = ancestors.size();
      std::reverse(ancestors.begin() + offsets[u], ancestors.end());
      stride = std::max(stride, base_pos + (offsets[u + 1] - offsets[u]));
    }
    // Keep tiny menus serial. Parallel chunks own disjoint output rows
    // and reuse the first row of each chunk for attention weights.
    const bool split = N >= 4 && stride * N * D >= 64 * 1024;
    const size_t slots = split ? N * stride : stride;
    if (attn_scores.size() < slots) attn_scores.resize(slots);

    for (uint32_t l = 0; l < h.n_layers; ++l) {
      if (cancelled()) return;
      const auto& lw = model->layers[l];
      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.attn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }

      if (model->use_conv1d) {
        const size_t pool_conv_off = static_cast<size_t>(l) * pool.max_nodes * D;
        uint16_t* pconv_base = pool.conv_pool.get() + pool_conv_off;
        for (uint32_t u = 0; u < N; ++u) {
          const float* raw_xb = b_xb.data() + static_cast<size_t>(u) * D;
          uint16_t* cur_c = pconv_base + static_cast<size_t>(start_idx + u) * D;
          for (uint32_t d = 0; d < D; ++d) cur_c[d] = fp32_to_fp16(raw_xb[d]);
        }
        const float* cw = lw.local_conv;
        for (uint32_t u = 0; u < N; ++u) {
          const TrieNode& nd = all_nodes[start_idx + u];
          const uint32_t pos = nd.pos;
          const int32_t p1 = nd.parent;
          const uint16_t* prev1 = nullptr;
          const uint16_t* prev2 = nullptr;
          if (p1 >= 0) {
            prev1 = pconv_base + static_cast<size_t>(p1) * D;
            int32_t p2 = all_nodes[p1].parent;
            if (p2 >= 0) {
              prev2 = pconv_base + static_cast<size_t>(p2) * D;
            } else if (pos >= 2) {
              prev2 = conv_row(l, pos - 2);
            }
          } else {
            if (pos >= 1) prev1 = conv_row(l, pos - 1);
            if (pos >= 2) prev2 = conv_row(l, pos - 2);
          }
          float* dst_xb = b_xb.data() + static_cast<size_t>(u) * D;
          for (uint32_t d = 0; d < D; ++d) {
            float acc = cw[d * 3 + 2] * dst_xb[d];
            if (prev1) acc += cw[d * 3 + 1] * fp16_to_fp32(prev1[d]);
            if (prev2) acc += cw[d * 3 + 0] * fp16_to_fp32(prev2[d]);
            dst_xb[d] += acc;
          }
        }
      }

      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      project_qkv(lw, N);

      if (model->use_value_residual) {
        if (l == 0) {
          std::memcpy(b_v0.data(), b_v.data(), static_cast<size_t>(N) * KVD * sizeof(float));
        } else {
          float a = lw.v_res_alpha;
          float b_w = 1.0f - a;
          size_t tot = static_cast<size_t>(N) * KVD;
          for (size_t i = 0; i < tot; ++i) b_v[i] = b_w * b_v[i] + a * b_v0[i];
        }
      }

      const size_t pool_kv_off = static_cast<size_t>(l) * pool.max_nodes * KVD;
      uint16_t* pk_base = pool.k_pool.get() + pool_kv_off;
      uint16_t* pv_base = pool.v_pool.get() + pool_kv_off;
      for (uint32_t u = 0; u < N; ++u) {
        float* qu = b_q.data() + static_cast<size_t>(u) * D;
        float* ku = b_k.data() + static_cast<size_t>(u) * KVD;
        float* vu = b_v.data() + static_cast<size_t>(u) * KVD;
        if (model->use_qk_norm) {
          for (uint32_t head = 0; head < H; ++head) {
            rms_norm(qu + head * HD, lw.q_norm, h.rms_norm_eps, HD, qu + head * HD);
          }
          for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
            rms_norm(ku + kvh * HD, lw.k_norm, h.rms_norm_eps, HD, ku + kvh * HD);
          }
        }
        const uint32_t pos = all_nodes[start_idx + u].pos;
        const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
        const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);
        apply_rope_vec(qu, H, HD, cos_row, sin_row);
        apply_rope_vec(ku, KVH, HD, cos_row, sin_row);

        uint16_t* k16_dst = pk_base + static_cast<size_t>(start_idx + u) * KVD;
        uint16_t* v16_dst = pv_base + static_cast<size_t>(start_idx + u) * KVD;
        fp32_to_fp16_vec(ku, k16_dst, KVD);
        fp32_to_fp16_vec(vu, v16_dst, KVD);
      }

      std::fill(b_attn.begin(), b_attn.begin() + static_cast<size_t>(N) * D, 0.0f);
      const size_t head_stride = static_cast<size_t>(h.max_seq_len) * HD;
      const size_t layer_off = static_cast<size_t>(l) * KVH * head_stride;
      const uint16_t* kc_base = k_cache.get() + layer_off;
      const uint16_t* vc_base = v_cache.get() + layer_off;
      auto attend = [&](uint32_t begin, uint32_t end) {
        float* row = attn_scores.data() + static_cast<size_t>(begin) * stride;
        for (uint32_t u = begin; u < end; ++u) {
          const auto* anc_nodes = ancestors.data() + offsets[u];
          const uint32_t n_anc = static_cast<uint32_t>(offsets[u + 1] - offsets[u]);
          const uint32_t tot_k = base_pos + n_anc;
          const float* qu = b_q.data() + static_cast<size_t>(u) * D;
          float* au = b_attn.data() + static_cast<size_t>(u) * D;

          for (uint32_t head = 0; head < H; ++head) {
            const float* qh = qu + head * HD;
            const uint32_t kvh = head / n_rep;
            const uint16_t* k_head = kc_base + static_cast<size_t>(kvh) * head_stride;
            const uint16_t* v_head = vc_base + static_cast<size_t>(kvh) * head_stride;
            float max_s = -1e30f;
            for (uint32_t t = 0; t < base_pos; ++t) {
              float sc = dot_f32_f16(qh, k_head + static_cast<size_t>(t) * HD, HD) * inv_sqrt_hd;
              row[t] = sc;
              if (sc > max_s) max_s = sc;
            }
            for (uint32_t a = 0; a < n_anc; ++a) {
              const uint16_t* kh = pk_base + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
              float sc = dot_f32_f16(qh, kh, HD) * inv_sqrt_hd;
              row[base_pos + a] = sc;
              if (sc > max_s) max_s = sc;
            }
            float sum_exp = 0.0f;
            for (uint32_t t = 0; t < tot_k; ++t) {
              float e = std::exp(row[t] - max_s);
              row[t] = e;
              sum_exp += e;
            }
            float inv_sum = 1.0f / sum_exp;
            float* oh = au + head * HD;
            for (uint32_t t = 0; t < base_pos; ++t) {
              float w = row[t] * inv_sum;
              axpy_f32_f16(oh, w, v_head + static_cast<size_t>(t) * HD, HD);
            }
            for (uint32_t a = 0; a < n_anc; ++a) {
              float w = row[base_pos + a] * inv_sum;
              const uint16_t* vh = pv_base + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
              axpy_f32_f16(oh, w, vh, HD);
            }
          }
        }

      };
      if (split)
        SylmThreadPool::instance().parallel_for_chunks(N, 2, 4u, attend);
      else
        attend(0, N);

      quantize_batch(b_attn.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.wo, b_attn.data(), b_qx.data(), b_xs.data(), N, b_xb.data(),
                              b_qx_pack.data());
      size_t tot_d = static_cast<size_t>(N) * D;
      for (size_t i = 0; i < tot_d; ++i) b_x[i] += b_xb[i];

      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.ffn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }
      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      swiglu(lw, N);
      quantize_batch(b_gate.data(), N, FF, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.w_down, b_gate.data(), b_qx.data(), b_xs.data(), N, b_xb.data(),
                              b_qx_pack.data());
      for (size_t i = 0; i < tot_d; ++i) b_x[i] += b_xb[i];
    }

    for (uint32_t u = 0; u < N; ++u) {
      rms_norm(b_x.data() + static_cast<size_t>(u) * D, model->final_norm, h.rms_norm_eps, D,
               out_hiddens + static_cast<size_t>(u) * D);
    }
  }

  float score_single_token_sn(const float* hidden, uint32_t tid) {
    const uint32_t D = model->hdr.d_model;
    const int8_t* erow = reinterpret_cast<const int8_t*>(model->tok_emb.data) +
                         static_cast<size_t>(tid) * D;
    float escale = model->tok_emb.scales[tid];
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 16 <= D; i += 16) {
      int8x16_t e8 = vld1q_s8(erow + i);
      int16x8_t e16_lo = vmovl_s8(vget_low_s8(e8));
      int16x8_t e16_hi = vmovl_s8(vget_high_s8(e8));
      acc0 = vfmaq_f32(acc0, vld1q_f32(hidden + i), vcvtq_f32_s32(vmovl_s16(vget_low_s16(e16_lo))));
      acc1 = vfmaq_f32(acc1, vld1q_f32(hidden + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(e16_lo))));
      acc2 = vfmaq_f32(acc2, vld1q_f32(hidden + i + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(e16_hi))));
      acc3 = vfmaq_f32(acc3, vld1q_f32(hidden + i + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(e16_hi))));
    }
    float dot = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    for (; i < D; ++i) dot += hidden[i] * static_cast<float>(erow[i]);
    return dot * escale;
#else
    float dot = 0.0f;
    for (uint32_t i = 0; i < D; ++i) dot += hidden[i] * static_cast<float>(erow[i]);
    return dot * escale;
#endif
  }

  void compute_log_probs(const float* hidden, float* out_log_probs) {
    matvec_q(model->tok_emb, hidden, qx_scratch.data(), out_log_probs);
    const uint32_t V = model->hdr.vocab_size;
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) {
      if (out_log_probs[i] > max_l) max_l = out_log_probs[i];
    }
    float sum_e = 0.0f;
    for (uint32_t i = 0; i < V; ++i) sum_e += std::exp(out_log_probs[i] - max_l);
    float lse = max_l + std::log(sum_e);
    for (uint32_t i = 0; i < V; ++i) out_log_probs[i] -= lse;
  }
};

static sylm_model_t* sylm_model_from_mmap_ptr(void* ptr, size_t fsize,
                                              sylm_load_status_t* out_status);

extern "C" {

SYLM_API sylm_model_t* sylm_model_load_fd(int fd) {
#if defined(_WIN32)
  (void)fd;
  return nullptr;
#else
  if (fd < 0) return nullptr;
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
      static_cast<size_t>(st.st_size) < kHeaderSize) {
    return nullptr;
  }
  const size_t fsize = static_cast<size_t>(st.st_size);
  void* ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) return nullptr;
  return sylm_model_from_mmap_ptr(ptr, fsize, nullptr);
#endif
}

SYLM_API sylm_model_t* sylm_model_load_mmap(const char* path) {
  return sylm_model_load_mmap_ex(path, nullptr);
}

SYLM_API sylm_model_t* sylm_model_load_mmap_ex(const char* path, sylm_load_status_t* out_status) {
  auto fail = [&](sylm_load_status_t st) -> sylm_model_t* {
    if (out_status) *out_status = st;
    return nullptr;
  };
  if (!path || path[0] == '\0') return fail(SYLM_LOAD_UNREADABLE);
  void* ptr = nullptr;
  size_t fsize = 0;
#if defined(_WIN32)
  int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
  if (wlen <= 0) return fail(SYLM_LOAD_UNREADABLE);
  std::vector<wchar_t> wpath(static_cast<size_t>(wlen));
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wlen);
  HANDLE hfile = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (hfile == INVALID_HANDLE_VALUE) return fail(SYLM_LOAD_UNREADABLE);
  LARGE_INTEGER li{};
  if (!GetFileSizeEx(hfile, &li)) {
    CloseHandle(hfile);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  if (li.QuadPart < 0 || static_cast<size_t>(li.QuadPart) < kHeaderSize) {
    CloseHandle(hfile);
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  fsize = static_cast<size_t>(li.QuadPart);
  HANDLE hmap = CreateFileMappingW(hfile, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(hfile);
  if (!hmap) {
    DWORD err = GetLastError();
    if (err == ERROR_NOT_ENOUGH_MEMORY || err == ERROR_OUTOFMEMORY) {
      return fail(SYLM_LOAD_OUT_OF_MEMORY);
    }
    return fail(SYLM_LOAD_UNREADABLE);
  }
  ptr = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(hmap);
  if (!ptr) {
    DWORD err = GetLastError();
    if (err == ERROR_NOT_ENOUGH_MEMORY || err == ERROR_OUTOFMEMORY) {
      return fail(SYLM_LOAD_OUT_OF_MEMORY);
    }
    return fail(SYLM_LOAD_UNREADABLE);
  }
#else
  int fd = open(path, O_RDONLY);
  if (fd < 0) {
    if (errno == ENOMEM) return fail(SYLM_LOAD_OUT_OF_MEMORY);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  struct stat st{};
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return fail(SYLM_LOAD_UNREADABLE);
  }
  if (st.st_size < 0 || static_cast<size_t>(st.st_size) < kHeaderSize) {
    close(fd);
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  fsize = static_cast<size_t>(st.st_size);
  ptr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  int mmap_errno = errno;
  close(fd);
  if (ptr == MAP_FAILED) {
    if (mmap_errno == ENOMEM) return fail(SYLM_LOAD_OUT_OF_MEMORY);
    return fail(SYLM_LOAD_UNREADABLE);
  }
#endif
  return sylm_model_from_mmap_ptr(ptr, fsize, out_status);
}

}  // extern "C"

static sylm_model_t* sylm_model_from_mmap_ptr(void* ptr, size_t fsize,
                                              sylm_load_status_t* out_status) try {
  auto fail = [&](sylm_load_status_t st) -> sylm_model_t* {
    if (out_status) *out_status = st;
    return nullptr;
  };
  std::unique_ptr<sylm_model> model;
  try {
    model = std::make_unique<sylm_model>();
  } catch (const std::bad_alloc&) {
#if defined(_WIN32)
    UnmapViewOfFile(ptr);
#else
    munmap(ptr, fsize);
#endif
    return fail(SYLM_LOAD_OUT_OF_MEMORY);
  }
  model->mmap_ptr = ptr;
  model->mmap_size = fsize;

  std::memcpy(&model->hdr, ptr, sizeof(Header));
  const auto& h = model->hdr;
  if (std::memcmp(h.magic, "SYLM", 4) != 0 || (h.version != 1 && h.version != 2)) {
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  if (h.vocab_size < kBaseVocabStart || h.d_model == 0 || h.d_ff == 0 || h.n_layers == 0 ||
      h.n_heads == 0 || h.n_kv_heads == 0 || h.max_seq_len == 0 || (h.d_model % h.n_heads) != 0 ||
      (h.n_heads % h.n_kv_heads) != 0) {
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  if (h.tok_offset > fsize || h.tok_size > fsize - h.tok_offset || h.weights_offset > fsize) {
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }

  model->head_dim = h.d_model / h.n_heads;
  model->kv_dim = h.n_kv_heads * model->head_dim;
  model->use_conv1d = (h.version >= 2) && ((h.flags & kFlagUseConv1d) != 0);
  model->use_qk_norm = (h.version >= 2) && ((h.flags & kFlagUseQkNorm) != 0);
  model->use_int4 = (h.version >= 2) && ((h.flags & kFlagQuantInt4G32) != 0);
  model->use_value_residual = (h.version >= 2) && ((h.flags & kFlagUseValueResidual) != 0);
  model->use_fp16_scales = (h.version >= 2) && ((h.flags & kFlagFp16Scales) != 0);
  uint32_t conv_k = (h.version >= 2 && h.conv_kernel > 0) ? h.conv_kernel : 3;
  // The INT4 packing and row kernels both use 32 values per scale.
  // Older headers leave the group size unset.
  constexpr uint32_t grp_sz = 32;
  if (model->use_int4 && h.qat_group_size != 0 && h.qat_group_size != grp_sz)
    return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);

  const uint8_t* base = static_cast<const uint8_t*>(ptr);
  const uint8_t* tok_ptr = base + h.tok_offset;
  size_t len_table_bytes = static_cast<size_t>(h.vocab_size) * sizeof(uint16_t);
  if (len_table_bytes > h.tok_size) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);

  std::vector<uint16_t> lens(h.vocab_size);
  std::memcpy(lens.data(), tok_ptr, len_table_bytes);
  size_t cur = len_table_bytes;
  model->tokens.resize(h.vocab_size);
  for (uint32_t i = 0; i < h.vocab_size; ++i) {
    if (cur + lens[i] > h.tok_size) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    std::string_view tok(reinterpret_cast<const char*>(tok_ptr + cur), lens[i]);
    cur += lens[i];
    if (i >= kBaseVocabStart && !tok.empty()) {
      bool all_ascii = true;
      for (unsigned char c : tok) {
        if (c >= 0x80) {
          all_ascii = false;
          break;
        }
      }
      if (all_ascii) {
        model->ascii_map[tok] = i;
        if (tok.size() > model->max_ascii_len) model->max_ascii_len = tok.size();
      } else {
        model->unicode_ids.push_back(i);
      }
    }
    model->tokens[i] = {tok.data(), lens[i], classify_token(i, tok)};
  }
  std::sort(model->unicode_ids.begin(), model->unicode_ids.end(), [&](uint32_t a, uint32_t b) {
    auto x = model->tokens[a].bytes(), y = model->tokens[b].bytes();
    return x != y ? x < y : a > b;
  });

  size_t woff = h.weights_offset;
  auto take_bytes = [&](size_t bytes) -> const uint8_t* {
    woff = align_up(woff);
    if (woff > fsize || bytes > fsize - woff) return nullptr;
    const uint8_t* p = base + woff;
    woff += bytes;
    return p;
  };
  auto take_fp32 = [&](size_t count) -> const float* {
    return reinterpret_cast<const float*>(take_bytes(count * sizeof(float)));
  };
  auto take_q8 = [&](uint32_t rows, uint32_t cols, QMatrix& out) -> bool {
    const uint8_t* d = take_bytes(static_cast<size_t>(rows) * cols);
    const float* s = take_fp32(rows);
    if (!d || !s) return false;
    out.data = d;
    out.scales = s;
    out.rows = rows;
    out.cols = cols;
    out.is_int4 = false;
    return true;
  };
  auto take_linear = [&](uint32_t rows, uint32_t cols, QMatrix& out) -> bool {
    if (!model->use_int4) return take_q8(rows, cols, out);
    if (cols % grp_sz != 0) return false;
    const uint8_t* d = take_bytes(static_cast<size_t>(rows) * (cols / 2));
    const size_t n_scales = static_cast<size_t>(rows) * (cols / grp_sz);
    if (!d) return false;
    if (model->use_fp16_scales) {
      const uint16_t* s16 = reinterpret_cast<const uint16_t*>(take_bytes(n_scales * sizeof(uint16_t)));
      if (!s16) return false;
      out.scales = nullptr;
      out.scales_f16 = s16;
    } else {
      const float* s = take_fp32(n_scales);
      if (!s) return false;
      out.scales = s;
      out.scales_f16 = nullptr;
    }
    out.data = d;
    out.rows = rows;
    out.cols = cols;
    out.group_size = grp_sz;
    out.is_int4 = true;
    return true;
  };

  if (!take_q8(h.vocab_size, h.d_model, model->tok_emb)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  model->layers.resize(h.n_layers);
  for (uint32_t l = 0; l < h.n_layers; ++l) {
    auto& lw = model->layers[l];
    lw.attn_norm = take_fp32(h.d_model);
    if (!lw.attn_norm) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (model->use_conv1d) {
      lw.local_conv = take_fp32(static_cast<size_t>(h.d_model) * conv_k);
      if (!lw.local_conv) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    }
    if (!take_linear(h.d_model, h.d_model, lw.wq)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(model->kv_dim, h.d_model, lw.wk)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(model->kv_dim, h.d_model, lw.wv)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(h.d_model, h.d_model, lw.wo)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (model->use_qk_norm) {
      lw.q_norm = take_fp32(model->head_dim);
      lw.k_norm = take_fp32(model->head_dim);
      if (!lw.q_norm || !lw.k_norm) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    }
    if (model->use_value_residual && l > 0) {
      const float* alpha_p = take_fp32(1);
      if (!alpha_p) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      lw.v_res_alpha = *alpha_p;
    }
    lw.ffn_norm = take_fp32(h.d_model);
    if (!lw.ffn_norm) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(h.d_ff, h.d_model, lw.w_gate)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(h.d_ff, h.d_model, lw.w_up)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    if (!take_linear(h.d_model, h.d_ff, lw.w_down)) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
  }
  model->final_norm = take_fp32(h.d_model);
  if (!model->final_norm) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);

  uint32_t half = model->head_dim / 2;
  model->rope_cos.resize(static_cast<size_t>(h.max_seq_len) * half);
  model->rope_sin.resize(static_cast<size_t>(h.max_seq_len) * half);
  for (uint32_t p = 0; p < h.max_seq_len; ++p) {
    for (uint32_t i = 0; i < half; ++i) {
      float freq = 1.0f / std::pow(h.rope_theta, static_cast<float>(2 * i) / model->head_dim);
      float ang = static_cast<float>(p) * freq;
      model->rope_cos[static_cast<size_t>(p) * half + i] = std::cos(ang);
      model->rope_sin[static_cast<size_t>(p) * half + i] = std::sin(ang);
    }
  }

  if (out_status) *out_status = SYLM_LOAD_OK;
  return model.release();
} catch (const std::bad_alloc&) {
  if (out_status) *out_status = SYLM_LOAD_OUT_OF_MEMORY;
  return nullptr;
}

extern "C" {

SYLM_API void sylm_model_free(sylm_model_t* model) { delete model; }

SYLM_API sylm_session_t* sylm_session_create(const sylm_model_t* model) {
  return sylm_session_create_ex(model, nullptr);
}

SYLM_API sylm_session_t* sylm_session_create_ex(
    const sylm_model_t* model,
    sylm_load_status_t* out_status) {
  if (!model) {
    if (out_status) *out_status = SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE;
    return nullptr;
  }
  try {
    sylm_session_t* sess = new sylm_session(model);
    if (out_status) *out_status = SYLM_LOAD_OK;
    return sess;
  } catch (const std::bad_alloc&) {
    if (out_status) *out_status = SYLM_LOAD_OUT_OF_MEMORY;
    return nullptr;
  }
}

SYLM_API void sylm_session_free(sylm_session_t* session) { delete session; }

SYLM_API void sylm_session_set_cancel_callback(
    sylm_session_t* session, sylm_cancel_fn should_cancel, const void* user_data) {
  session->should_cancel = should_cancel;
  session->cancel_data = user_data;
}

SYLM_API void sylm_session_trim_memory(sylm_session_t* session) {
  if (!session) return;
  session->cached_ids.clear();
  session->interrupted_prefix.clear();
  session->k_cache.reset();
  session->v_cache.reset();
  session->conv_hist.clear();
  Workspace<float>().swap(session->b_x);
  Workspace<float>().swap(session->b_xb);
  Workspace<float>().swap(session->b_q);
  Workspace<float>().swap(session->b_k);
  Workspace<float>().swap(session->b_v);
  Workspace<float>().swap(session->b_v0);
  Workspace<float>().swap(session->b_attn);
  Workspace<float>().swap(session->b_gate);
  Workspace<float>().swap(session->b_up);
  Workspace<int8_t>().swap(session->b_qx);
  Workspace<int8_t>().swap(session->b_qx_pack);
  Workspace<float>().swap(session->b_xs);
  Workspace<uint16_t>().swap(session->b_conv);
  session->invalidate_ephemeral_caches();
  std::vector<sylm_session::RankedBatch>().swap(session->recent_batches);
  session->tier3_pool.release();
  session->pred_pool.release();
  std::unordered_map<uint64_t, int32_t>().swap(session->cand_edge_to_node);
}

SYLM_API int sylm_session_set_context(sylm_session_t* session, const char* utf8_text,
                                      size_t byte_len) {
  if (!session || !session->model) return -1;
  std::string_view sv(utf8_text ? utf8_text : "", byte_len);
  auto ids = session->model->encode(sv, /*add_bos=*/true);

  const uint32_t max_ctx = session->model->hdr.max_seq_len - 32;
  if (ids.size() > max_ctx) {
    ids.erase(ids.begin(), ids.begin() + (ids.size() - max_ctx));
  }
  if (ids.empty()) ids.push_back(kBosId);

  size_t common = 0;
  const auto& prefix = session->interrupted_prefix.empty() ? session->cached_ids
                                                           : session->interrupted_prefix;
  size_t min_len = std::min(prefix.size(), ids.size());
  while (common < min_len && prefix[common] == ids[common]) {
    ++common;
  }
  session->interrupted_prefix.clear();

  if (common == ids.size() && common == session->cached_ids.size()) {
    return static_cast<int>(ids.size());
  }

  // Zero-compute commit KV-cache transfer: on a pure context append (the 99% commit hot path),
  // promote any already-computed prefix tokens from `cand_pool` directly into `k_cache/v_cache/conv_hist`
  // before clearing ephemeral caches. Turns a 10-char commit from 10 forward steps into 0-1 steps!
  bool transferred_final = false;
  if (common == session->cached_ids.size() && common < ids.size() && session->cand_pool_valid &&
      !session->cand_pool.nodes.empty()) {
    session->ensure_caches();
    const auto& h = session->model->hdr;
    const uint32_t D = h.d_model;
    const uint32_t KVD = session->model->kv_dim;
    const uint32_t max_nodes = session->cand_pool.max_nodes;
    int32_t cur_parent = -1;
    int32_t last_nid = -1;
    size_t promoted = 0;
    for (size_t u = common; u < ids.size(); ++u) {
      uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                     static_cast<uint64_t>(ids[u]);
      auto it = session->cand_edge_to_node.find(key);
      if (it == session->cand_edge_to_node.end()) break;
      int32_t nid = it->second;
      if (nid < 0 || static_cast<uint32_t>(nid) >= session->cand_pool.nodes.size()) break;
      if (session->cand_pool.nodes[nid].pos != static_cast<uint32_t>(u)) break;
      const uint32_t KVH = h.n_kv_heads;
      const uint32_t HD = session->model->head_dim;
      const size_t head_stride = static_cast<size_t>(h.max_seq_len) * HD;
      for (uint32_t l = 0; l < h.n_layers; ++l) {
        const size_t layer_kv = static_cast<size_t>(l) * KVH * head_stride;
        const size_t src_kv =
            (static_cast<size_t>(l) * max_nodes + static_cast<size_t>(nid)) * KVD;
        for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
          const size_t dst_kv =
              layer_kv + static_cast<size_t>(kvh) * head_stride + static_cast<size_t>(u) * HD;
          std::memcpy(session->k_cache.get() + dst_kv,
                      session->cand_pool.k_pool.get() + src_kv + static_cast<size_t>(kvh) * HD,
                      static_cast<size_t>(HD) * sizeof(uint16_t));
          std::memcpy(session->v_cache.get() + dst_kv,
                      session->cand_pool.v_pool.get() + src_kv + static_cast<size_t>(kvh) * HD,
                      static_cast<size_t>(HD) * sizeof(uint16_t));
        }
        if (session->model->use_conv1d) {
          const size_t src_c =
              (static_cast<size_t>(l) * max_nodes + static_cast<size_t>(nid)) * D;
          std::memcpy(session->conv_row(l, static_cast<uint32_t>(u)),
                      session->cand_pool.conv_pool.get() + src_c,
                      static_cast<size_t>(D) * sizeof(uint16_t));
        }
      }
      cur_parent = nid;
      last_nid = nid;
      ++promoted;
    }
    if (promoted > 0) {
      common += promoted;
      if (common == ids.size() && last_nid >= 0 &&
          static_cast<size_t>(last_nid + 1) * D <= session->cand_hiddens.size()) {
        std::memcpy(session->last_hidden.data(),
                    session->cand_hiddens.data() + static_cast<size_t>(last_nid) * D,
                    static_cast<size_t>(D) * sizeof(float));
        transferred_final = true;
      }
    }
  }

  session->invalidate_ephemeral_caches();
  if (transferred_final) {
    session->cached_ids = std::move(ids);
    session->retain_conv_tail();
    return static_cast<int>(session->cached_ids.size());
  }
  if (common == ids.size() && common > 0) {
    common = ids.size() - 1;
  }

  // An edit before the retained convolution history needs a fresh prefill.
  if (!session->can_resume_conv(common)) common = 0;
  const size_t n_new = ids.size() - common;
  if (n_new == 1) {
    session->step_token(ids[common], static_cast<uint32_t>(common), session->last_hidden.data());
  } else {
    constexpr size_t chunk = sylm_session::kBatchRows;
    for (size_t off = 0; off < n_new; off += chunk) {
      const uint32_t pos = static_cast<uint32_t>(common + off);
      session->prefill(ids.data() + pos, static_cast<uint32_t>(std::min(chunk, n_new - off)), pos);
      if (session->cancelled()) break;
    }
  }
  // Only the suffix can have been overwritten. Reusing the intact prefix
  // keeps the next key on the same incremental path as an uninterrupted request.
  if (session->cancelled()) {
    ids.resize(common);
    session->interrupted_prefix = std::move(ids);
    session->cached_ids.clear();
    return -1;
  }
  session->cached_ids = std::move(ids);
  session->retain_conv_tail();
  return static_cast<int>(session->cached_ids.size());
}

static int score_encoded_candidates(sylm_session_t* session, const std::vector<uint32_t>* encoded,
                                    size_t candidate_count, float* out_scores, int length_norm) {
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t D = session->model->hdr.d_model;
  // Cross-keystroke persistent candidate prefix-trie KV-cache:
  // Reuses KV/Conv1d/hidden states for prefixes already computed on earlier keystrokes under
  // the same left context, forwarding ONLY newly appended suffix nodes in one batched GEMM.
  const auto& hdr = session->model->hdr;
  constexpr uint32_t kCap = sylm_session::kMaxCandCacheNodes;
  bool any_multi_token = false;
  for (size_t c = 0; c < candidate_count; ++c) {
    if (encoded[c].size() > 1) {
      any_multi_token = true;
      break;
    }
  }
  if (!any_multi_token) {
    for (size_t c = 0; c < candidate_count; ++c) {
      const auto& cids = encoded[c];
      if (cids.empty()) {
        out_scores[c] = -1e9f;
        continue;
      }
      out_scores[c] = session->score_single_token_sn(session->last_hidden.data(), cids[0]);
    }
    return 0;
  }

  std::vector<uint32_t> key;
  if (candidate_count <= sylm_session::kRankedWords) {
    size_t size = 1 + candidate_count;
    for (size_t i = 0; i < candidate_count; ++i) size += encoded[i].size();
    if (size <= sylm_session::kBatchKeyLimit) {
      // Preserve boundaries and ordering even if the concatenated tokens match.
      key.reserve(size);
      key.push_back(length_norm != 0);
      for (size_t i = 0; i < candidate_count; ++i) {
        const auto& ids = encoded[i];
        key.push_back(static_cast<uint32_t>(ids.size()));
        key.insert(key.end(), ids.begin(), ids.end());
      }
      for (const auto& result : session->recent_batches) {
        if (result.key == key) {
          if (session->cancelled()) return -1;
          std::copy_n(result.scores, candidate_count, out_scores);
          return 0;
        }
      }
    }
  }

  session->cand_pool.ensure_capacity(kCap, hdr.n_layers, session->model->kv_dim, D,
                                     session->model->use_conv1d);
  if (!session->cand_pool_valid) {
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
    session->cand_pool_valid = true;
  }

  std::vector<std::vector<int32_t>> cand_parents(candidate_count);
  auto try_populate_cache = [&]() -> int32_t {
    const uint32_t old_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
    std::vector<sylm_session::TrieNode> added_nodes;
    std::vector<std::pair<uint64_t, int32_t>> added_edges;
    for (size_t c = 0; c < candidate_count; ++c) {
      const auto& cids = encoded[c];
      if (cids.empty()) continue;
      auto& pars = cand_parents[c];
      pars.resize(cids.size());
      int32_t cur_parent = -1;
      for (size_t j = 0; j < cids.size(); ++j) {
        pars[j] = cur_parent;
        if (j + 1 < cids.size()) {
          uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                         static_cast<uint64_t>(cids[j]);
          auto it = session->cand_edge_to_node.find(key);
          if (it != session->cand_edge_to_node.end()) {
            cur_parent = it->second;
          } else {
            if (old_n + added_nodes.size() >= kCap) {
              for (const auto& kv : added_edges) session->cand_edge_to_node.erase(kv.first);
              return -1;  // capacity overflow
            }
            int32_t nid = static_cast<int32_t>(old_n + added_nodes.size());
            added_nodes.push_back({cids[j], base_pos + static_cast<uint32_t>(j), cur_parent});
            session->cand_edge_to_node.emplace(key, nid);
            added_edges.emplace_back(key, nid);
            cur_parent = nid;
          }
        }
      }
    }
    for (const auto& nd : added_nodes) session->cand_pool.nodes.push_back(nd);
    return static_cast<int32_t>(added_nodes.size());
  };

  const uint32_t old_n_before = static_cast<uint32_t>(session->cand_pool.nodes.size());
  int32_t n_new = try_populate_cache();
  uint32_t start_idx = old_n_before;
  if (n_new < 0 && old_n_before > 0) {
    // Evict stale keystroke cache and retry fresh in the already-allocated pool (zero malloc).
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
    start_idx = 0;
    n_new = try_populate_cache();
  }

  if (n_new >= 0) {
    if (n_new > 0) {
      // A short continuation check can touch just one branch of the primary
      // candidate list. Keep its siblings for the next key while there is
      // room for another full batch of warm prefixes.
      constexpr int32_t kShortContinuation = 4;
      const auto pooled = session->cand_pool.nodes.size();
      const bool supplemental = n_new <= kShortContinuation &&
                                pooled <= kCap - sylm_session::kWarmPrefixRows;
      if (start_idx > 0 && pooled > sylm_session::kWarmPrefixRows && !supplemental) {
        start_idx = session->compact_prefixes(start_idx, cand_parents);
      }
      const uint32_t total_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
      session->cand_hiddens.resize(static_cast<size_t>(total_n) * D);
      session->step_pool_batch(session->cand_pool, start_idx, static_cast<uint32_t>(n_new),
                               base_pos,
                               session->cand_hiddens.data() + static_cast<size_t>(start_idx) * D);
      if (session->cancelled()) {
        session->invalidate_ephemeral_caches();
        return -1;
      }
    }
    for (size_t c = 0; c < candidate_count; ++c) {
      const auto& cids = encoded[c];
      if (cids.empty()) {
        out_scores[c] = -1e9f;
        continue;
      }
      const auto& pars = cand_parents[c];
      float total = 0.0f;
      for (size_t j = 0; j < cids.size(); ++j) {
        const float* h_ptr =
            (pars[j] < 0) ? session->last_hidden.data()
                          : (session->cand_hiddens.data() + static_cast<size_t>(pars[j]) * D);
        total += session->score_single_token_sn(h_ptr, cids[j]);
      }
      if (length_norm) total /= static_cast<float>(cids.size());
      out_scores[c] = total;
    }
    if (n_new > 0 && !key.empty()) {
      auto& recent = session->recent_batches;
      if (recent.empty()) recent.reserve(sylm_session::kRecentBatches);
      if (recent.size() < sylm_session::kRecentBatches) recent.emplace_back();
      auto& result = recent[session->next_batch];
      session->next_batch = (session->next_batch + 1) % sylm_session::kRecentBatches;
      result.key = std::move(key);
      std::copy_n(out_scores, candidate_count, result.scores);
    }
    return 0;
  }

  // Divergent long sentences can exhaust the trie even with an empty cache.
  // Keep the same KV budget and batch both halves without tokenizing them again.
  if (candidate_count > 1) {
    const size_t mid = candidate_count / 2;
    if (score_encoded_candidates(session, encoded, mid, out_scores, length_norm) != 0 ||
        session->cancelled()) return -1;
    return score_encoded_candidates(session, encoded + mid, candidate_count - mid,
                                    out_scores + mid, length_norm);
  }

  // A single candidate longer than the pool only needs the previous hidden state.
  const auto& ids = encoded[0];
  float total = session->score_single_token_sn(session->last_hidden.data(), ids.front());
  std::vector<float> hidden(D);
  for (size_t j = 1; j < ids.size(); ++j) {
    session->step_token(ids[j - 1], base_pos + static_cast<uint32_t>(j - 1), hidden.data());
    if (session->cancelled()) return -1;
    total += session->score_single_token_sn(hidden.data(), ids[j]);
  }
  out_scores[0] = length_norm ? total / static_cast<float>(ids.size()) : total;
  session->retain_conv_tail();
  return 0;
}

SYLM_API int sylm_score_candidates(sylm_session_t* session, const char* const* candidates_utf8,
                                   size_t candidate_count, float* out_scores, int length_norm) {
  if (!session || !session->model || !candidates_utf8 || !out_scores) return -1;
  if (candidate_count == 0) return 0;
  if (session->cached_ids.empty() && sylm_session_set_context(session, "", 0) < 0) return -1;
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = session->model->hdr.max_seq_len;
  const uint32_t avail = (max_seq > base_pos) ? (max_seq - base_pos) : 1;

  std::vector<std::vector<uint32_t>> encoded(candidate_count);
  for (size_t c = 0; c < candidate_count; ++c) {
    const char* cstr = candidates_utf8[c];
    if (cstr && cstr[0] != '\0') {
      encoded[c] = session->model->encode(cstr, /*add_bos=*/false);
      if (encoded[c].size() > avail) encoded[c].resize(avail);
    }
  }
  return score_encoded_candidates(session, encoded.data(), candidate_count, out_scores, length_norm);
}

}  // extern "C"

namespace {

inline bool is_ascii_word_char(unsigned char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

inline bool is_valid_utf8_ime_text(std::string_view s) {
  if (s.empty()) return false;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    unsigned char b0 = p[i];
    uint32_t cp = 0;
    size_t len = 0;
    if (b0 < 0x80) {
      if (b0 < 0x20 || b0 == 0x7F) return false;
      cp = b0;
      len = 1;
    } else if ((b0 & 0xE0) == 0xC0) {
      len = 2;
      if (i + 2 > n || (p[i + 1] & 0xC0) != 0x80) return false;
      cp = ((b0 & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      if (cp < 0x80) return false;
    } else if ((b0 & 0xF0) == 0xE0) {
      len = 3;
      if (i + 3 > n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80) return false;
      cp = ((b0 & 0x0Fu) << 12) | ((p[i + 1] & 0x3Fu) << 6) | (p[i + 2] & 0x3Fu);
      if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    } else if ((b0 & 0xF8) == 0xF0) {
      len = 4;
      if (i + 4 > n || (p[i + 1] & 0xC0) != 0x80 || (p[i + 2] & 0xC0) != 0x80 ||
          (p[i + 3] & 0xC0) != 0x80) {
        return false;
      }
      cp = ((b0 & 0x07u) << 18) | ((p[i + 1] & 0x3Fu) << 12) | ((p[i + 2] & 0x3Fu) << 6) |
           (p[i + 3] & 0x3Fu);
      if (cp < 0x10000 || cp > 0x10FFFF) return false;
    } else {
      return false;
    }
    if (cp == 0xFFFD) return false;
    i += len;
  }
  return true;
}

TokenKind classify_token(uint32_t tid, std::string_view s) {
  if (tid < kByteOffset) return TokenKind::Invalid;
  // Raw byte tokens must not leave control characters or UTF-8 fragments.
  if (tid < kByteOffset + 256) {
    const uint32_t byte = tid - kByteOffset;
    if (byte < 0x20 || byte >= 0x7F) return TokenKind::Invalid;
  }
  if (!is_valid_utf8_ime_text(s) || s.find_first_not_of(' ') == std::string_view::npos)
    return TokenKind::Invalid;
  if (s == "，" || s == "。" || s == "！" || s == "？" || s == "、" || s == "；" ||
      s == "：" || s == "," || s == "." || s == "!" || s == "?" || s == ":" || s == ";" ||
      s == "-") return TokenKind::Punctuation;
  if (is_ascii_word_char(static_cast<unsigned char>(s.front()))) return TokenKind::AsciiWord;
  return TokenKind::Text;
}

inline std::string canonical_punct_key(const std::string& s) {
  if (s == "," || s == "，") return ",";
  if (s == "." || s == "。") return ".";
  if (s == "?" || s == "？") return "?";
  if (s == "!" || s == "！") return "!";
  if (s == ":" || s == "：") return ":";
  if (s == ";" || s == "；") return ";";
  return s;
}

int predict_next_impl(sylm_session_t* session, int beam_width, int max_steps, int top_k,
                      sylm_prediction_t* out_preds, bool allow_ascii_word_continuation) {
  if (!session || !session->model || !out_preds || top_k <= 0) return 0;
  if (session->cached_ids.empty() && sylm_session_set_context(session, "", 0) < 0) return 0;
  if (session->cancelled()) return 0;
  beam_width = std::clamp(beam_width, 1, 8);
  max_steps = std::clamp(max_steps, 1, 4);

  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = session->model->hdr.max_seq_len;
  if (base_pos + static_cast<uint32_t>(max_steps) >= max_seq) return 0;

  const uint32_t V = session->model->hdr.vocab_size;

  // After a committed English/ASCII word (e.g. "PR"), post-commit prediction should suggest
  // Chinese continuations or punctuation rather than broken mid-word fragments ("O", "O_").
  bool block_step0_ascii_word = false;
  if (!allow_ascii_word_continuation && !session->cached_ids.empty()) {
    uint32_t last_tid = session->cached_ids.back();
    if (last_tid < session->model->tokens.size()) {
      const std::string_view last_s = session->model->tokens[last_tid].bytes();
      if (!last_s.empty() && is_ascii_word_char(static_cast<unsigned char>(last_s.back()))) {
        block_step0_ascii_word = true;
      }
    }
  }

  struct Beam {
    std::vector<uint32_t> seq;
    float score;
    int32_t node_id = -1;
  };
  std::vector<Beam> all_results;

  session->compute_log_probs(session->last_hidden.data(), session->logits.data());
  auto is_bad_ime_token = [&](uint32_t tid, bool allow_punct, bool is_step0) {
    const auto kind = session->model->tokens[tid].kind;
    return kind == TokenKind::Invalid || (!allow_punct && kind == TokenKind::Punctuation) ||
           (is_step0 && block_step0_ascii_word && kind == TokenKind::AsciiWord);
  };
  for (uint32_t fid = 0; fid < V; ++fid) {
    if (is_bad_ime_token(fid, /*allow_punct=*/true, /*is_step0=*/true)) {
      session->logits[fid] = -1e9f;
    }
  }

  std::vector<uint32_t> idx(V);
  for (uint32_t i = 0; i < V; ++i) idx[i] = i;
  std::partial_sort(idx.begin(), idx.begin() + beam_width, idx.end(),
                    [&](uint32_t a, uint32_t b) { return session->logits[a] > session->logits[b]; });

  std::vector<Beam> beams;
  for (int b = 0; b < beam_width; ++b) {
    uint32_t tid = idx[b];
    if (session->logits[tid] <= -1e8f) continue;
    float lp = session->logits[tid];
    all_results.push_back({{tid}, lp, -1});
    if (!is_bad_ime_token(tid, /*allow_punct=*/false, /*is_step0=*/true)) {
      beams.push_back({{tid}, lp, -1});
    }
  }

  // Expanding top-4 beams with 4 children each yields up to 16+ multi-token candidates
  // while batching all beams through both backbone and tied INT8 LM head in ONE weight pass.
  if (static_cast<int>(beams.size()) > 4) beams.resize(4);
  if (max_steps > 1 && !beams.empty()) {
    const auto& hdr = session->model->hdr;
    const uint32_t D = hdr.d_model;
    const uint32_t max_pred_nodes = static_cast<uint32_t>(max_steps * std::max(beam_width, 4));
    session->pred_pool.ensure_capacity(std::max<uint32_t>(max_pred_nodes, 32), hdr.n_layers,
                                       session->model->kv_dim, D, session->model->use_conv1d);
    session->pred_pool.nodes.clear();

    std::vector<float> step_hiddens;
    std::vector<float> batch_logits;
    for (int step = 1; step < max_steps && !beams.empty(); ++step) {
      const uint32_t N = static_cast<uint32_t>(beams.size());
      const uint32_t start_idx = static_cast<uint32_t>(session->pred_pool.nodes.size());
      const uint32_t pos = base_pos + static_cast<uint32_t>(step - 1);
      for (uint32_t bi = 0; bi < N; ++bi) {
        session->pred_pool.nodes.push_back({beams[bi].seq.back(), pos, beams[bi].node_id});
        beams[bi].node_id = static_cast<int32_t>(start_idx + bi);
      }
      step_hiddens.resize(static_cast<size_t>(N) * D);
      session->step_pool_batch(session->pred_pool, start_idx, N, base_pos, step_hiddens.data());
      if (session->cancelled()) return 0;

      // Batched tied INT8 LM-head across all N beams (reads tok_emb ONCE instead of N times)
      batch_logits.resize(static_cast<size_t>(N) * V);
      if (N == 1) {
        session->compute_log_probs(step_hiddens.data(), batch_logits.data());
      } else {
        if (session->b_qx.size() < static_cast<size_t>(N) * D)
          session->b_qx.resize(static_cast<size_t>(N) * D);
        if (session->b_qx_pack.size() < static_cast<size_t>(N) * D)
          session->b_qx_pack.resize(static_cast<size_t>(N) * D);
        if (session->b_xs.size() < N) session->b_xs.resize(N);
        quantize_batch(step_hiddens.data(), N, D, session->b_qx.data(), session->b_xs.data(),
                       session->b_qx_pack.data());
        matmul_q_batch_prequant(session->model->tok_emb, step_hiddens.data(), session->b_qx.data(),
                                session->b_xs.data(), N, batch_logits.data(),
                                session->b_qx_pack.data());
        for (uint32_t bi = 0; bi < N; ++bi) {
          float* lp = batch_logits.data() + static_cast<size_t>(bi) * V;
          float max_l = -1e30f;
          for (uint32_t v = 0; v < V; ++v) {
            if (lp[v] > max_l) max_l = lp[v];
          }
          float sum_e = 0.0f;
          for (uint32_t v = 0; v < V; ++v) sum_e += std::exp(lp[v] - max_l);
          float lse = max_l + std::log(sum_e);
          for (uint32_t v = 0; v < V; ++v) lp[v] -= lse;
        }
      }

      std::vector<Beam> next_beams;
      int expand = std::min(4, std::max(3, beam_width));
      for (uint32_t bi = 0; bi < N; ++bi) {
        const auto& bm = beams[bi];
        float* lp = batch_logits.data() + static_cast<size_t>(bi) * V;
        for (uint32_t fid = 0; fid < V; ++fid) {
          if (is_bad_ime_token(fid, /*allow_punct=*/false, /*is_step0=*/false)) {
            lp[fid] = -1e9f;
          }
        }
        std::partial_sort(idx.begin(), idx.begin() + expand, idx.end(),
                          [&](uint32_t a, uint32_t b) { return lp[a] > lp[b]; });
        for (int e = 0; e < expand; ++e) {
          uint32_t tid = idx[e];
          if (lp[tid] <= -1e8f) continue;
          float ns = bm.score + lp[tid];
          auto nseq = bm.seq;
          nseq.push_back(tid);
          float norm_s = ns / std::pow(static_cast<float>(nseq.size()), 0.75f);
          all_results.push_back({nseq, norm_s, bm.node_id});
          next_beams.push_back({std::move(nseq), ns, bm.node_id});
        }
      }
      std::sort(next_beams.begin(), next_beams.end(),
                [](const Beam& a, const Beam& b) { return a.score > b.score; });
      if (static_cast<int>(next_beams.size()) > beam_width) next_beams.resize(beam_width);
      beams = std::move(next_beams);
    }
  }

  std::sort(all_results.begin(), all_results.end(),
            [](const Beam& a, const Beam& b) { return a.score > b.score; });

  int written = 0;
  std::vector<std::string> seen;
  std::vector<std::string> seen_punct;
  for (const auto& r : all_results) {
    if (written >= top_k) break;
    std::string txt = session->model->decode(r.seq);
    if (txt.size() >= sizeof(out_preds[0].text) || !is_valid_utf8_ime_text(txt)) continue;
    if (std::find(seen.begin(), seen.end(), txt) != seen.end()) continue;
    std::string pkey = canonical_punct_key(txt);
    if (std::find(seen_punct.begin(), seen_punct.end(), pkey) != seen_punct.end()) continue;
    // Skip single-token strict prefixes of already-selected higher-scored multi-token candidates.
    if (r.seq.size() == 1) {
      bool is_prefix = false;
      for (const auto& prev : seen) {
        if (prev.size() > txt.size() && prev.compare(0, txt.size(), txt) == 0) {
          is_prefix = true;
          break;
        }
      }
      if (is_prefix) continue;
    }
    seen.push_back(txt);
    seen_punct.push_back(pkey);
    std::strncpy(out_preds[written].text, txt.c_str(), sizeof(out_preds[written].text) - 1);
    out_preds[written].text[sizeof(out_preds[written].text) - 1] = '\0';
    out_preds[written].score = r.score;
    ++written;
  }
  return written;
}

}  // namespace

extern "C" {

SYLM_API int sylm_predict_next(sylm_session_t* session, int beam_width, int max_steps, int top_k,
                               sylm_prediction_t* out_preds) {
  return predict_next_impl(session, beam_width, max_steps, top_k, out_preds,
                           /*allow_ascii_word_continuation=*/false);
}

SYLM_API int sylm_complete_prefix(sylm_session_t* session, const char* prefix_utf8,
                                  size_t prefix_len, int max_steps, int top_k,
                                  sylm_prediction_t* out_preds) {
  if (!session || !session->model || !prefix_utf8 || prefix_len == 0 || !out_preds) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
  auto saved_ids = session->cached_ids;
  auto saved_hidden = session->last_hidden;

  auto pids = session->model->encode(std::string_view(prefix_utf8, prefix_len), /*add_bos=*/false);
  uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  if (base_pos + pids.size() + 4 >= session->model->hdr.max_seq_len) return 0;

  for (size_t i = 0; i < pids.size(); ++i) {
    session->step_token(pids[i], base_pos + static_cast<uint32_t>(i), session->last_hidden.data());
    session->cached_ids.push_back(pids[i]);
  }
  int n = predict_next_impl(session, /*beam_width=*/4, max_steps, top_k, out_preds,
                            /*allow_ascii_word_continuation=*/true);
  session->cached_ids = std::move(saved_ids);
  session->last_hidden = std::move(saved_hidden);
  session->retain_conv_tail();
  return n;
}

SYLM_API int sylm_generate_from_pinyin(sylm_session_t* session, const char* const* syllables,
                                       const char* const* allowed_chars_utf8, size_t syllable_count,
                                       int beam_width, int top_k, sylm_hypothesis_t* out_hyps) {
  if (!session || !session->model || !syllables || !allowed_chars_utf8 || !out_hyps) return 0;
  if (syllable_count == 0 || top_k <= 0) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }

  const sylm_model* m = session->model;
  auto it_py = m->ascii_map.find("\t\x1e<PY>");
  auto it_hz = m->ascii_map.find("\t\x1e<HZ>");
  if (it_py == m->ascii_map.end() || it_hz == m->ascii_map.end()) return 0;

  beam_width = std::clamp(beam_width, 1, 8);
  top_k = std::clamp(top_k, 1, beam_width);

  std::vector<uint32_t> prompt_ids;
  prompt_ids.reserve(syllable_count + 2);
  prompt_ids.push_back(it_py->second);
  for (size_t s = 0; s < syllable_count; ++s) {
    if (!syllables[s] || syllables[s][0] == '\0') return 0;
    std::string key = std::string("\t\x1e") + syllables[s];
    auto it = m->ascii_map.find(key);
    if (it == m->ascii_map.end()) return 0;
    prompt_ids.push_back(it->second);
  }
  prompt_ids.push_back(it_hz->second);

  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t P = static_cast<uint32_t>(prompt_ids.size());
  if (base_pos + P + syllable_count >= m->hdr.max_seq_len) return 0;

  // Parse allowed single-char token IDs per syllable up front
  std::vector<std::vector<uint32_t>> allowed_by_step(syllable_count);
  for (size_t s = 0; s < syllable_count; ++s) {
    const char* raw = allowed_chars_utf8[s];
    if (!raw || raw[0] == '\0') return 0;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(raw);
    const size_t n = std::strlen(raw);
    auto& dst = allowed_by_step[s];
    for (size_t i = 0; i < n;) {
      uint8_t b0 = p[i];
      size_t clen = 1;
      if ((b0 & 0xE0) == 0xC0) clen = 2;
      else if ((b0 & 0xF0) == 0xE0) clen = 3;
      else if ((b0 & 0xF8) == 0xF0) clen = 4;
      if (i + clen <= n) {
        if (uint32_t id = m->unicode_id(std::string_view(raw + i, clen))) dst.push_back(id);
      }
      i += clen;
    }
    if (dst.empty()) return 0;
    std::sort(dst.begin(), dst.end());
    dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
  }

  // Fast exact-query hit cache (e.g. candidate drawer paging / repeated Rime filter queries)
  if (session->tier3_cache_valid && session->tier3_last_beam == beam_width &&
      session->tier3_last_topk >= top_k && session->tier3_last_prompt_ids == prompt_ids &&
      session->tier3_last_allowed == allowed_by_step) {
    int n_ret = std::min<int>(top_k, static_cast<int>(session->tier3_last_hyps.size()));
    for (int i = 0; i < n_ret; ++i) out_hyps[i] = session->tier3_last_hyps[i];
    return n_ret;
  }

  const uint32_t D = m->hdr.d_model;
  const uint32_t L = m->hdr.n_layers;
  const uint32_t KVD = m->kv_dim;
  const uint32_t max_nodes = P + static_cast<uint32_t>(syllable_count) * static_cast<uint32_t>(beam_width);

  auto& pool = session->tier3_pool;
  bool reallocated = (pool.max_nodes < max_nodes || !pool.k_pool);
  if (reallocated) {
    pool.ensure_capacity(std::max<uint32_t>(max_nodes, 160), L, KVD, D, m->use_conv1d);
    session->tier3_cached_prompt_ids.clear();
  }

  // 1. Incremental <PY> syl_1..syl_n KV-cache reuse:
  // Preserve already-computed K/V/Conv1d states for the common <PY> syllable prefix in pool[0..lcp-1]
  // and only prefill the newly appended syllables + <HZ> in ONE batched forward.
  uint32_t lcp = 0;
  if (session->tier3_cache_valid && !reallocated) {
    const size_t max_lcp = std::min(session->tier3_cached_prompt_ids.size(), prompt_ids.size() - 1);
    while (lcp < max_lcp && session->tier3_cached_prompt_ids[lcp] == prompt_ids[lcp]) {
      ++lcp;
    }
  }
  pool.nodes.resize(lcp);
  for (uint32_t u = lcp; u < P; ++u) {
    pool.nodes.push_back({prompt_ids[u], base_pos + u, (u == 0) ? -1 : static_cast<int32_t>(u - 1)});
  }
  const uint32_t prefill_n = P - lcp;
  std::vector<float> h_buf(
      static_cast<size_t>(std::max<uint32_t>(prefill_n, static_cast<uint32_t>(beam_width))) * D);
  session->step_pool_batch(pool, lcp, prefill_n, base_pos, h_buf.data());

  // Record <PY> syl_1..syl_n (excluding <HZ> at P-1) as valid prefix in tier3_pool[0..P-2]
  session->tier3_cached_prompt_ids.assign(prompt_ids.begin(), prompt_ids.end() - 1);
  session->tier3_cache_valid = true;

  struct BeamState {
    float score = 0.0f;
    int32_t node_id = -1;
    std::vector<uint32_t> seq;
    std::vector<float> hidden;
  };
  std::vector<BeamState> beams(1);
  beams[0].score = 0.0f;
  beams[0].node_id = static_cast<int32_t>(P - 1);
  beams[0].hidden.assign(h_buf.data() + static_cast<size_t>(prefill_n - 1) * D,
                         h_buf.data() + static_cast<size_t>(prefill_n) * D);

  struct CandExp {
    float score;
    int32_t parent_node;
    uint32_t tid;
    size_t parent_beam;
  };
  std::vector<CandExp> exps;
  std::vector<float> step_logits;

  // 2. Syllable-by-syllable constrained beam search (batched by beam_width)
  for (size_t s = 0; s < syllable_count; ++s) {
    const auto& allowed = allowed_by_step[s];
    step_logits.resize(allowed.size());
    exps.clear();

    for (size_t bi = 0; bi < beams.size(); ++bi) {
      const float* bh = beams[bi].hidden.data();
      float max_l = -1e30f;
      for (size_t mi = 0; mi < allowed.size(); ++mi) {
        float sc = session->score_single_token_sn(bh, allowed[mi]);
        step_logits[mi] = sc;
        if (sc > max_l) max_l = sc;
      }
      float sum_e = 0.0f;
      for (size_t mi = 0; mi < allowed.size(); ++mi) sum_e += std::exp(step_logits[mi] - max_l);
      float lse = max_l + std::log(sum_e);

      // Keep only top beam_width expansions per beam
      std::vector<size_t> idxs(allowed.size());
      for (size_t mi = 0; mi < allowed.size(); ++mi) idxs[mi] = mi;
      size_t k_take = std::min<size_t>(static_cast<size_t>(beam_width), allowed.size());
      std::partial_sort(idxs.begin(), idxs.begin() + k_take, idxs.end(),
                        [&](size_t a, size_t b) { return step_logits[a] > step_logits[b]; });
      for (size_t j = 0; j < k_take; ++j) {
        size_t mi = idxs[j];
        exps.push_back({beams[bi].score + (step_logits[mi] - lse), beams[bi].node_id, allowed[mi], bi});
      }
    }

    std::sort(exps.begin(), exps.end(), [](const CandExp& a, const CandExp& b) { return a.score > b.score; });
    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), exps.size());

    if (s + 1 == syllable_count) {
      int written = 0;
      for (size_t i = 0; i < keep && written < top_k; ++i) {
        std::vector<uint32_t> seq = beams[exps[i].parent_beam].seq;
        seq.push_back(exps[i].tid);
        std::string txt = m->decode(seq);
        if (txt.empty()) continue;
        std::strncpy(out_hyps[written].text, txt.c_str(), sizeof(out_hyps[written].text) - 1);
        out_hyps[written].text[sizeof(out_hyps[written].text) - 1] = '\0';
        out_hyps[written].score = exps[i].score;
        ++written;
      }
      session->tier3_last_prompt_ids = std::move(prompt_ids);
      session->tier3_last_allowed = std::move(allowed_by_step);
      session->tier3_last_beam = beam_width;
      session->tier3_last_topk = top_k;
      session->tier3_last_hyps.assign(out_hyps, out_hyps + written);
      return written;
    }

    // Append all `keep` surviving beams and advance them in ONE batched GEMM
    const uint32_t start_idx = static_cast<uint32_t>(pool.nodes.size());
    const uint32_t pos = base_pos + P + static_cast<uint32_t>(s);
    for (size_t i = 0; i < keep; ++i) {
      pool.nodes.push_back({exps[i].tid, pos, exps[i].parent_node});
    }
    session->step_pool_batch(pool, start_idx, static_cast<uint32_t>(keep), base_pos, h_buf.data());

    std::vector<BeamState> next_beams(keep);
    for (size_t i = 0; i < keep; ++i) {
      next_beams[i].score = exps[i].score;
      next_beams[i].node_id = static_cast<int32_t>(start_idx + i);
      next_beams[i].seq = beams[exps[i].parent_beam].seq;
      next_beams[i].seq.push_back(exps[i].tid);
      next_beams[i].hidden.assign(h_buf.data() + i * D, h_buf.data() + (i + 1) * D);
    }
    beams = std::move(next_beams);
  }
  return 0;
}

SYLM_API int sylm_score_token_profile(sylm_session_t* session, const char* candidate_utf8,
                                      float* out_char_scores, size_t max_chars) {
  if (!session || !session->model || !candidate_utf8 || !out_char_scores || max_chars == 0) {
    return -1;
  }
  if (candidate_utf8[0] == '\0') return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }

  const sylm_model* m = session->model;
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = m->hdr.max_seq_len;
  const uint32_t avail = (max_seq > base_pos) ? (max_seq - base_pos) : 1;
  const uint32_t D = m->hdr.d_model;

  // Tokenize identically to `m->encode(candidate_utf8, false)` while recording how many tokens
  // correspond to each UTF-8 codepoint (1 token for normal Hanzi, 1..4 for rare byte fallbacks).
  std::vector<uint32_t> tokens;
  std::vector<size_t> char_tok_counts;
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(candidate_utf8);
  const size_t nbytes = std::strlen(candidate_utf8);
  size_t i = 0;
  while (i < nbytes && tokens.size() < avail) {
    uint8_t b0 = raw[i];
    if (b0 < 0x80) {
      size_t limit = std::min(m->max_ascii_len, nbytes - i);
      bool matched = false;
      for (size_t l = limit; l >= 2; --l) {
        std::string_view key(reinterpret_cast<const char*>(raw + i), l);
        auto it = m->ascii_map.find(key);
        if (it != m->ascii_map.end()) {
          tokens.push_back(it->second);
          // Attribute an ASCII multi-byte token to its first codepoint and 0 to the rest so
          // output length stays aligned with UTF-8 codepoint count.
          char_tok_counts.push_back(1);
          for (size_t k = 1; k < l; ++k) char_tok_counts.push_back(0);
          i += l;
          matched = true;
          break;
        }
      }
      if (!matched) {
        tokens.push_back(kByteOffset + b0);
        char_tok_counts.push_back(1);
        i += 1;
      }
    } else {
      size_t seq_len = 1;
      if ((b0 & 0xE0) == 0xC0) seq_len = 2;
      else if ((b0 & 0xF0) == 0xE0) seq_len = 3;
      else if ((b0 & 0xF8) == 0xF0) seq_len = 4;
      if (i + seq_len <= nbytes) {
        std::string_view key(reinterpret_cast<const char*>(raw + i), seq_len);
        if (uint32_t id = m->unicode_id(key)) {
          tokens.push_back(id);
          char_tok_counts.push_back(1);
          i += seq_len;
          continue;
        }
        size_t added = 0;
        for (size_t k = 0; k < seq_len && tokens.size() < avail; ++k) {
          tokens.push_back(kByteOffset + raw[i + k]);
          ++added;
        }
        char_tok_counts.push_back(added);
        i += seq_len;
      } else {
        tokens.push_back(kByteOffset + b0);
        char_tok_counts.push_back(1);
        i += 1;
      }
    }
  }
  if (tokens.empty()) return 0;

  // Ensure cand_pool contains tokens[0 .. tokens.size() - 2] (0 forward passes on cache hit).
  const auto& hdr = m->hdr;
  constexpr uint32_t kCap = sylm_session::kMaxCandCacheNodes;
  session->cand_pool.ensure_capacity(kCap, hdr.n_layers, m->kv_dim, D, m->use_conv1d);
  if (!session->cand_pool_valid) {
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
    session->cand_pool_valid = true;
  }

  std::vector<int32_t> parents(tokens.size(), -1);
  auto ensure_nodes = [&]() -> int32_t {
    const uint32_t old_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
    std::vector<sylm_session::TrieNode> added_nodes;
    std::vector<std::pair<uint64_t, int32_t>> added_edges;
    int32_t cur_parent = -1;
    for (size_t j = 0; j < tokens.size(); ++j) {
      parents[j] = cur_parent;
      if (j + 1 < tokens.size()) {
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(cur_parent + 1)) << 32) |
                       static_cast<uint64_t>(tokens[j]);
        auto it = session->cand_edge_to_node.find(key);
        if (it != session->cand_edge_to_node.end()) {
          cur_parent = it->second;
        } else {
          if (old_n + added_nodes.size() >= kCap) {
            for (const auto& kv : added_edges) session->cand_edge_to_node.erase(kv.first);
            return -1;
          }
          int32_t nid = static_cast<int32_t>(old_n + added_nodes.size());
          added_nodes.push_back({tokens[j], base_pos + static_cast<uint32_t>(j), cur_parent});
          session->cand_edge_to_node.emplace(key, nid);
          added_edges.emplace_back(key, nid);
          cur_parent = nid;
        }
      }
    }
    for (const auto& nd : added_nodes) session->cand_pool.nodes.push_back(nd);
    return static_cast<int32_t>(added_nodes.size());
  };

  uint32_t start_idx = static_cast<uint32_t>(session->cand_pool.nodes.size());
  int32_t n_new = ensure_nodes();
  if (n_new < 0 && start_idx > 0) {
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
    start_idx = 0;
    n_new = ensure_nodes();
  }
  if (n_new < 0) return -1;
  if (n_new > 0) {
    const uint32_t total_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
    session->cand_hiddens.resize(static_cast<size_t>(total_n) * D);
    session->step_pool_batch(session->cand_pool, start_idx, static_cast<uint32_t>(n_new), base_pos,
                             session->cand_hiddens.data() + static_cast<size_t>(start_idx) * D);
  }

  size_t tok_cursor = 0;
  size_t out_n = std::min(char_tok_counts.size(), max_chars);
  for (size_t c = 0; c < out_n; ++c) {
    size_t cnt = char_tok_counts[c];
    float sum = 0.0f;
    for (size_t k = 0; k < cnt && tok_cursor < tokens.size(); ++k, ++tok_cursor) {
      int32_t par = parents[tok_cursor];
      const float* h_ptr =
          (par < 0) ? session->last_hidden.data()
                    : (session->cand_hiddens.data() + static_cast<size_t>(par) * D);
      sum += session->score_single_token_sn(h_ptr, tokens[tok_cursor]);
    }
    out_char_scores[c] = sum;
  }
  return static_cast<int>(out_n);
}

SYLM_API int sylm_patch_span(sylm_session_t* session, const char* prefix_utf8,
                             const char* const* allowed_chars_utf8,
                             const float* const* allowed_penalties, size_t span_len,
                             const char* suffix_utf8, int beam_width, int top_k,
                             sylm_hypothesis_t* out_hyps) {
  if (!session || !session->model || !allowed_chars_utf8 || !out_hyps) return 0;
  if (span_len == 0 || span_len > 6 || top_k <= 0) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }

  const sylm_model* m = session->model;
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t D = m->hdr.d_model;
  const auto& hdr = m->hdr;
  constexpr uint32_t kCap = sylm_session::kMaxCandCacheNodes;

  beam_width = std::clamp(beam_width, 1, 8);
  top_k = std::clamp(top_k, 1, beam_width);

  const std::string prefix_str = prefix_utf8 ? std::string(prefix_utf8) : std::string();
  const std::string suffix_str = suffix_utf8 ? std::string(suffix_utf8) : std::string();
  std::vector<uint32_t> prefix_ids =
      prefix_str.empty() ? std::vector<uint32_t>{} : m->encode(prefix_str, /*add_bos=*/false);
  std::vector<uint32_t> suffix_ids =
      suffix_str.empty() ? std::vector<uint32_t>{} : m->encode(suffix_str, /*add_bos=*/false);

  const size_t total_seq = prefix_ids.size() + span_len + suffix_ids.size();
  if (base_pos + total_seq >= hdr.max_seq_len) return 0;

  // Parse allowed single-char token IDs & optional per-char prior penalties per span step.
  struct AllowedEntry {
    uint32_t tid;
    float penalty;
  };
  std::vector<std::vector<AllowedEntry>> allowed_by_step(span_len);
  for (size_t s = 0; s < span_len; ++s) {
    const char* raw = allowed_chars_utf8[s];
    if (!raw || raw[0] == '\0') return 0;
    const float* pens = allowed_penalties ? allowed_penalties[s] : nullptr;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(raw);
    const size_t n = std::strlen(raw);
    std::unordered_map<uint32_t, float> best_pen;
    size_t cp_idx = 0;
    for (size_t i = 0; i < n;) {
      uint8_t b0 = p[i];
      size_t clen = 1;
      if ((b0 & 0xE0) == 0xC0) clen = 2;
      else if ((b0 & 0xF0) == 0xE0) clen = 3;
      else if ((b0 & 0xF8) == 0xF0) clen = 4;
      if (i + clen <= n) {
        if (uint32_t id = m->unicode_id(std::string_view(raw + i, clen))) {
          float pen = pens ? pens[cp_idx] : 0.0f;
          auto bit = best_pen.find(id);
          if (bit == best_pen.end() || pen > bit->second) {
            best_pen[id] = pen;
          }
        }
      }
      i += clen;
      ++cp_idx;
    }
    if (best_pen.empty()) return 0;
    auto& dst = allowed_by_step[s];
    dst.reserve(best_pen.size());
    for (const auto& kv : best_pen) dst.push_back({kv.first, kv.second});
    std::sort(dst.begin(), dst.end(),
              [](const AllowedEntry& a, const AllowedEntry& b) { return a.tid < b.tid; });
  }

  // Reserve room in cand_pool without evicting unless required.
  session->cand_pool.ensure_capacity(kCap, hdr.n_layers, m->kv_dim, D, m->use_conv1d);
  if (!session->cand_pool_valid) {
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
    session->cand_pool_valid = true;
  }
  const size_t worst_needed =
      prefix_ids.size() + static_cast<size_t>(beam_width) * (span_len + suffix_ids.size()) + 4;
  if (worst_needed >= kCap) return 0;
  if (session->cand_pool.nodes.size() + worst_needed >= kCap) {
    session->cand_pool.nodes.clear();
    session->cand_edge_to_node.clear();
    session->cand_hiddens.clear();
  }

  // Helper: insert a single (parent, tid, abs_pos) edge into cand_pool if missing, queuing it.
  auto get_or_queue_node = [&](int32_t parent_id, uint32_t tid, uint32_t abs_pos,
                               uint32_t& queued_start, uint32_t& queued_count) -> int32_t {
    uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(parent_id + 1)) << 32) |
                   static_cast<uint64_t>(tid);
    auto it = session->cand_edge_to_node.find(key);
    if (it != session->cand_edge_to_node.end()) return it->second;
    int32_t nid = static_cast<int32_t>(session->cand_pool.nodes.size());
    if (queued_count == 0) queued_start = static_cast<uint32_t>(nid);
    session->cand_pool.nodes.push_back({tid, abs_pos, parent_id});
    session->cand_edge_to_node.emplace(key, nid);
    ++queued_count;
    return nid;
  };
  auto flush_queued = [&](uint32_t queued_start, uint32_t queued_count) {
    if (queued_count == 0) return;
    const uint32_t total_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
    session->cand_hiddens.resize(static_cast<size_t>(total_n) * D);
    session->step_pool_batch(session->cand_pool, queued_start, queued_count, base_pos,
                             session->cand_hiddens.data() + static_cast<size_t>(queued_start) * D);
  };

  // 1. Anchor onto prefix in cand_pool (0 forward passes when already cached from Tier-1!)
  int32_t prefix_node_id = -1;
  std::vector<int32_t> prefix_parents(prefix_ids.size(), -1);
  {
    uint32_t q_start = 0, q_cnt = 0;
    for (size_t j = 0; j < prefix_ids.size(); ++j) {
      prefix_parents[j] = prefix_node_id;
      prefix_node_id =
          get_or_queue_node(prefix_node_id, prefix_ids[j], base_pos + static_cast<uint32_t>(j),
                            q_start, q_cnt);
    }
    flush_queued(q_start, q_cnt);
  }
  float prefix_score = 0.0f;
  for (size_t j = 0; j < prefix_ids.size(); ++j) {
    const float* h_ptr =
        (prefix_parents[j] < 0)
            ? session->last_hidden.data()
            : (session->cand_hiddens.data() + static_cast<size_t>(prefix_parents[j]) * D);
    prefix_score += session->score_single_token_sn(h_ptr, prefix_ids[j]);
  }

  // 2. Narrow constrained beam search over ONLY `span_len` positions (reusing cand_pool!)
  struct PatchBeam {
    float score = 0.0f;
    int32_t node_id = -1;
    std::vector<uint32_t> seq;
  };
  std::vector<PatchBeam> beams(1);
  beams[0].score = prefix_score;
  beams[0].node_id = prefix_node_id;

  struct CandExp {
    float score;
    int32_t parent_node;
    uint32_t tid;
    size_t parent_beam;
  };
  std::vector<CandExp> exps;
  std::vector<float> step_scores;

  for (size_t s = 0; s < span_len; ++s) {
    const auto& allowed = allowed_by_step[s];
    step_scores.resize(allowed.size());
    exps.clear();
    for (size_t bi = 0; bi < beams.size(); ++bi) {
      const float* bh =
          (beams[bi].node_id < 0)
              ? session->last_hidden.data()
              : (session->cand_hiddens.data() + static_cast<size_t>(beams[bi].node_id) * D);
      for (size_t mi = 0; mi < allowed.size(); ++mi) {
        step_scores[mi] = session->score_single_token_sn(bh, allowed[mi].tid) + allowed[mi].penalty;
      }
      std::vector<size_t> idxs(allowed.size());
      for (size_t mi = 0; mi < allowed.size(); ++mi) idxs[mi] = mi;
      size_t k_take = std::min<size_t>(static_cast<size_t>(beam_width), allowed.size());
      std::partial_sort(idxs.begin(), idxs.begin() + k_take, idxs.end(),
                        [&](size_t a, size_t b) { return step_scores[a] > step_scores[b]; });
      for (size_t j = 0; j < k_take; ++j) {
        size_t mi = idxs[j];
        exps.push_back({beams[bi].score + step_scores[mi], beams[bi].node_id, allowed[mi].tid, bi});
      }
    }
    std::sort(exps.begin(), exps.end(),
              [](const CandExp& a, const CandExp& b) { return a.score > b.score; });
    size_t keep = std::min<size_t>(static_cast<size_t>(beam_width), exps.size());

    const bool need_hidden_after = (s + 1 < span_len) || !suffix_ids.empty();
    const uint32_t abs_pos = base_pos + static_cast<uint32_t>(prefix_ids.size() + s);
    uint32_t q_start = 0, q_cnt = 0;
    std::vector<PatchBeam> next_beams(keep);
    for (size_t i = 0; i < keep; ++i) {
      next_beams[i].score = exps[i].score;
      next_beams[i].seq = beams[exps[i].parent_beam].seq;
      next_beams[i].seq.push_back(exps[i].tid);
      if (need_hidden_after) {
        next_beams[i].node_id =
            get_or_queue_node(exps[i].parent_node, exps[i].tid, abs_pos, q_start, q_cnt);
      }
    }
    if (need_hidden_after) flush_queued(q_start, q_cnt);
    beams = std::move(next_beams);
  }

  // 3. Evaluate right-context `suffix_ids` across all surviving beams in ONE batched Trie-GEMM pass.
  if (!suffix_ids.empty()) {
    std::vector<std::vector<int32_t>> suf_parents(beams.size(),
                                                  std::vector<int32_t>(suffix_ids.size(), -1));
    uint32_t q_start = 0, q_cnt = 0;
    const uint32_t suf_base_pos = base_pos + static_cast<uint32_t>(prefix_ids.size() + span_len);
    for (size_t bi = 0; bi < beams.size(); ++bi) {
      int32_t cur = beams[bi].node_id;
      for (size_t j = 0; j < suffix_ids.size(); ++j) {
        suf_parents[bi][j] = cur;
        if (j + 1 < suffix_ids.size()) {
          cur = get_or_queue_node(cur, suffix_ids[j], suf_base_pos + static_cast<uint32_t>(j),
                                  q_start, q_cnt);
        }
      }
    }
    flush_queued(q_start, q_cnt);
    for (size_t bi = 0; bi < beams.size(); ++bi) {
      float suf_score = 0.0f;
      for (size_t j = 0; j < suffix_ids.size(); ++j) {
        int32_t par = suf_parents[bi][j];
        const float* h_ptr =
            (par < 0) ? session->last_hidden.data()
                      : (session->cand_hiddens.data() + static_cast<size_t>(par) * D);
        suf_score += session->score_single_token_sn(h_ptr, suffix_ids[j]);
      }
      beams[bi].score += suf_score;
    }
    std::sort(beams.begin(), beams.end(),
              [](const PatchBeam& a, const PatchBeam& b) { return a.score > b.score; });
  }

  // 4. Emit top_k full-sentence hypotheses.
  int written = 0;
  std::vector<std::string> emitted;
  for (size_t i = 0; i < beams.size() && written < top_k; ++i) {
    std::string full = prefix_str + m->decode(beams[i].seq) + suffix_str;
    if (full.empty() || std::find(emitted.begin(), emitted.end(), full) != emitted.end()) continue;
    emitted.push_back(full);
    std::strncpy(out_hyps[written].text, full.c_str(), sizeof(out_hyps[written].text) - 1);
    out_hyps[written].text[sizeof(out_hyps[written].text) - 1] = '\0';
    out_hyps[written].score = beams[i].score;
    ++written;
  }
  return written;
}

}  // extern "C"
