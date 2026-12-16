// Single-core ARM64 NEON (vdotq_s32) 32-node Candidate-Trie latency & dirty-RAM probe
// for SongyanOmni v10-S and v10-M (mHC + Frozen-Base GQA + Shared FFN + Top-1 Pack FFN + Engram + FP32 Router).
//
// Build & run (macOS ARM64):
//   clang++ -O3 -std=c++20 -mcpu=apple-m1 -march=armv8.2-a+dotprod \
//       runtime/tests/bench_omni_v10_trie.cc -o .scratch/bench_omni_v10_trie && .scratch/bench_omni_v10_trie

#include <arm_neon.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct TierSpec {
  const char* name;
  int n_layers;
  int d_model;
  int n_heads;
  int n_kv_heads;
  int head_dim;
  int shared_ffn;
  int pack_ffn;
  int mhc_streams;
  int n_packs_active;
  int engram_dim;
  int engram_buckets;
  int vocab_size;
};

struct Q4Matrix {
  int rows;
  int cols;
  int n_groups;
  std::vector<uint8_t> nibbles;  // [rows * cols / 2]
  std::vector<float> scales;     // [rows * n_groups]

  void init(int r, int c) {
    rows = r;
    cols = c;
    n_groups = c / 32;
    nibbles.assign(static_cast<size_t>(r) * (c / 2), 0x88);
    scales.assign(static_cast<size_t>(r) * n_groups, 0.01f);
  }
};

// Dynamic INT8 quantization of 4-token batch activation [4, cols] per group-32
static inline void quantize_x4_g32(const float* x0, const float* x1, const float* x2,
                                   const float* x3, int cols, int8_t* q0, int8_t* q1, int8_t* q2,
                                   int8_t* q3, float* s0, float* s1, float* s2, float* s3) {
  int ng = cols / 32;
  const float* xs[4] = {x0, x1, x2, x3};
  int8_t* qs[4] = {q0, q1, q2, q3};
  float* ss[4] = {s0, s1, s2, s3};
  for (int b = 0; b < 4; ++b) {
    for (int g = 0; g < ng; ++g) {
      const float* xp = xs[b] + g * 32;
      float amax = 1e-6f;
      for (int i = 0; i < 32; ++i) {
        float v = std::fabs(xp[i]);
        if (v > amax) amax = v;
      }
      float inv = 127.0f / amax;
      ss[b][g] = amax / 127.0f;
      int8_t* qp = qs[b] + g * 32;
      for (int i = 0; i < 32; ++i) {
        qp[i] = static_cast<int8_t>(std::lrintf(xp[i] * inv));
      }
    }
  }
}

// Authentic 4-token batched ARM64 NEON Q4_G32 SDOT GEMM (matching sylm_engine.cc hot loop)
static void gemm4_q4_g32(const Q4Matrix& w, const int8_t* q0, const int8_t* q1, const int8_t* q2,
                         const int8_t* q3, const float* s0, const float* s1, const float* s2,
                         const float* s3, float* y0, float* y1, float* y2, float* y3) {
  const int rows = w.rows;
  const int ng = w.n_groups;
  const int row_bytes = w.cols / 2;
  const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
  const int8x16_t eight = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

  for (int r = 0; r < rows; ++r) {
    const uint8_t* wp = w.nibbles.data() + static_cast<size_t>(r) * row_bytes;
    const float* ws = w.scales.data() + static_cast<size_t>(r) * ng;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (int g = 0; g < ng; ++g) {
      uint8x16_t packed = vld1q_u8(wp + g * 16);
      int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask_lo)), eight);
      int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), eight);
      int off = g * 32;

      int32x4_t a0 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q0 + off)), w_hi, vld1q_s8(q0 + off + 16));
      int32x4_t a1 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q1 + off)), w_hi, vld1q_s8(q1 + off + 16));
      int32x4_t a2 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q2 + off)), w_hi, vld1q_s8(q2 + off + 16));
      int32x4_t a3 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q3 + off)), w_hi, vld1q_s8(q3 + off + 16));

      float wsg = ws[g];
      sum0 += static_cast<float>(vaddvq_s32(a0)) * (wsg * s0[g]);
      sum1 += static_cast<float>(vaddvq_s32(a1)) * (wsg * s1[g]);
      sum2 += static_cast<float>(vaddvq_s32(a2)) * (wsg * s2[g]);
      sum3 += static_cast<float>(vaddvq_s32(a3)) * (wsg * s3[g]);
    }
    y0[r] = sum0;
    y1[r] = sum1;
    y2[r] = sum2;
    y3[r] = sum3;
  }
}

static void bench_tier(const TierSpec& sp, int trie_nodes = 32, int ctx_len = 48) {
  // Allocate per-layer weights (realistic L2/L3 cache pressure — distinct tensors per layer!)
  struct LayerW {
    Q4Matrix wq, wk, wv, wo;
    Q4Matrix sh_gate, sh_up, sh_down;
    Q4Matrix pk_gate, pk_up, pk_down;
    std::vector<float> router_w;  // [n_packs * d_model] fp32
    std::vector<int8_t> engram_t; // read-only mmap simulation for layers 2, 6
  };
  std::vector<LayerW> layers(sp.n_layers);
  for (int l = 0; l < sp.n_layers; ++l) {
    layers[l].wq.init(sp.d_model, sp.d_model);
    layers[l].wk.init(sp.n_kv_heads * sp.head_dim, sp.d_model);
    layers[l].wv.init(sp.n_kv_heads * sp.head_dim, sp.d_model);
    layers[l].wo.init(sp.d_model, sp.d_model);
    layers[l].sh_gate.init(sp.shared_ffn, sp.d_model);
    layers[l].sh_up.init(sp.shared_ffn, sp.d_model);
    layers[l].sh_down.init(sp.d_model, sp.shared_ffn);
    layers[l].pk_gate.init(sp.pack_ffn, sp.d_model);
    layers[l].pk_up.init(sp.pack_ffn, sp.d_model);
    layers[l].pk_down.init(sp.d_model, sp.pack_ffn);
    layers[l].router_w.assign(static_cast<size_t>(sp.n_packs_active) * sp.d_model, 0.01f);
    if (l == 2 || l == 6) {
      layers[l].engram_t.assign(static_cast<size_t>(sp.engram_buckets) * sp.engram_dim, 1);
    }
  }

  // Scratch buffers & FP16-equivalent KV cache
  const int max_ff = std::max(sp.shared_ffn, sp.pack_ffn);
  const int kv_dim = sp.n_kv_heads * sp.head_dim;
  std::vector<float> x_streams(static_cast<size_t>(trie_nodes) * sp.mhc_streams * sp.d_model, 0.1f);
  std::vector<float> h_buf(static_cast<size_t>(4) * sp.d_model, 0.1f);
  std::vector<float> q_buf(static_cast<size_t>(4) * sp.d_model, 0.0f);
  std::vector<float> k_buf(static_cast<size_t>(4) * kv_dim, 0.0f);
  std::vector<float> v_buf(static_cast<size_t>(4) * kv_dim, 0.0f);
  std::vector<float> o_buf(static_cast<size_t>(4) * sp.d_model, 0.0f);
  std::vector<float> g_buf(static_cast<size_t>(4) * max_ff, 0.0f);
  std::vector<float> u_buf(static_cast<size_t>(4) * max_ff, 0.0f);
  std::vector<int8_t> qx(static_cast<size_t>(4) * max_ff, 0);
  std::vector<float> sx(static_cast<size_t>(4) * (max_ff / 32), 0.01f);
  // Cached KV for prefix context (ctx_len + trie_nodes)
  std::vector<float> k_cache(static_cast<size_t>(sp.n_layers) * (ctx_len + trie_nodes) * kv_dim, 0.05f);
  std::vector<float> v_cache(static_cast<size_t>(sp.n_layers) * (ctx_len + trie_nodes) * kv_dim, 0.05f);
  // Target-token output row dot product (Z-loss O(1) scoring: only 1 dot product per trie node!)
  std::vector<float> out_emb(static_cast<size_t>(trie_nodes) * sp.d_model, 0.02f);

  auto run_once = [&]() -> float {
    float checksum = 0.0f;
    for (int b0 = 0; b0 < trie_nodes; b0 += 4) {
      for (int l = 0; l < sp.n_layers; ++l) {
        const auto& lw = layers[l];
        // 1. mHC collapse n_streams -> 1xD
        for (int b = 0; b < 4; ++b) {
          float* dst = h_buf.data() + b * sp.d_model;
          const float* src0 = x_streams.data() + static_cast<size_t>(b0 + b) * sp.mhc_streams * sp.d_model;
          float w = 1.0f / static_cast<float>(sp.mhc_streams);
          for (int d = 0; d < sp.d_model; ++d) {
            float acc = 0.0f;
            for (int s = 0; s < sp.mhc_streams; ++s) acc += src0[s * sp.d_model + d] * w;
            dst[d] = acc;
          }
        }
        // 2. Q/K/V projections (Q4_G32 batched-4 NEON SDOT)
        quantize_x4_g32(h_buf.data(), h_buf.data() + sp.d_model, h_buf.data() + 2 * sp.d_model,
                        h_buf.data() + 3 * sp.d_model, sp.d_model, qx.data(), qx.data() + sp.d_model,
                        qx.data() + 2 * sp.d_model, qx.data() + 3 * sp.d_model, sx.data(),
                        sx.data() + sp.d_model / 32, sx.data() + 2 * (sp.d_model / 32),
                        sx.data() + 3 * (sp.d_model / 32));
        gemm4_q4_g32(lw.wq, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     q_buf.data(), q_buf.data() + sp.d_model, q_buf.data() + 2 * sp.d_model,
                     q_buf.data() + 3 * sp.d_model);
        gemm4_q4_g32(lw.wk, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     k_buf.data(), k_buf.data() + kv_dim, k_buf.data() + 2 * kv_dim,
                     k_buf.data() + 3 * kv_dim);
        gemm4_q4_g32(lw.wv, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     v_buf.data(), v_buf.data() + kv_dim, v_buf.data() + 2 * kv_dim,
                     v_buf.data() + 3 * kv_dim);

        // 3. Causal GQA attention against ctx_len prefix KV
        const float* kc = k_cache.data() + static_cast<size_t>(l) * (ctx_len + trie_nodes) * kv_dim;
        const float* vc = v_cache.data() + static_cast<size_t>(l) * (ctx_len + trie_nodes) * kv_dim;
        int n_rep = sp.n_heads / sp.n_kv_heads;
        for (int b = 0; b < 4; ++b) {
          for (int h = 0; h < sp.n_heads; ++h) {
            int kvh = h / n_rep;
            const float* qh = q_buf.data() + b * sp.d_model + h * sp.head_dim;
            float* oh = o_buf.data() + b * sp.d_model + h * sp.head_dim;
            std::memset(oh, 0, sizeof(float) * sp.head_dim);
            float inv_t = 1.0f / static_cast<float>(ctx_len);
            for (int t = 0; t < ctx_len; ++t) {
              const float* kt = kc + t * kv_dim + kvh * sp.head_dim;
              const float* vt = vc + t * kv_dim + kvh * sp.head_dim;
              float dot = 0.0f;
              for (int d = 0; d < sp.head_dim; ++d) dot += qh[d] * kt[d];
              float att = inv_t * (1.0f + 0.001f * dot);
              for (int d = 0; d < sp.head_dim; ++d) oh[d] += att * vt[d];
            }
          }
        }
        // 4. Wo projection
        quantize_x4_g32(o_buf.data(), o_buf.data() + sp.d_model, o_buf.data() + 2 * sp.d_model,
                        o_buf.data() + 3 * sp.d_model, sp.d_model, qx.data(), qx.data() + sp.d_model,
                        qx.data() + 2 * sp.d_model, qx.data() + 3 * sp.d_model, sx.data(),
                        sx.data() + sp.d_model / 32, sx.data() + 2 * (sp.d_model / 32),
                        sx.data() + 3 * (sp.d_model / 32));
        gemm4_q4_g32(lw.wo, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     h_buf.data(), h_buf.data() + sp.d_model, h_buf.data() + 2 * sp.d_model,
                     h_buf.data() + 3 * sp.d_model);

        // 5. FP32 Router + Shared FFN + Top-1 Active Pack FFN (+ Engram lookup at L2, L6)
        for (int b = 0; b < 4; ++b) {
          const float* hb = h_buf.data() + b * sp.d_model;
          for (int p = 0; p < sp.n_packs_active; ++p) {
            float rl = 0.0f;
            const float* rp = lw.router_w.data() + p * sp.d_model;
            for (int d = 0; d < sp.d_model; ++d) rl += hb[d] * rp[d];
            checksum += rl * 1e-6f;
          }
          if (!lw.engram_t.empty()) {
            size_t bucket = (static_cast<size_t>((b0 + b + 17) * 2654435761u)) % sp.engram_buckets;
            const int8_t* ep = lw.engram_t.data() + bucket * sp.engram_dim;
            checksum += static_cast<float>(ep[0] + ep[sp.engram_dim - 1]) * 1e-6f;
          }
        }
        quantize_x4_g32(h_buf.data(), h_buf.data() + sp.d_model, h_buf.data() + 2 * sp.d_model,
                        h_buf.data() + 3 * sp.d_model, sp.d_model, qx.data(), qx.data() + sp.d_model,
                        qx.data() + 2 * sp.d_model, qx.data() + 3 * sp.d_model, sx.data(),
                        sx.data() + sp.d_model / 32, sx.data() + 2 * (sp.d_model / 32),
                        sx.data() + 3 * (sp.d_model / 32));
        // Shared FFN
        gemm4_q4_g32(lw.sh_gate, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     g_buf.data(), g_buf.data() + sp.shared_ffn, g_buf.data() + 2 * sp.shared_ffn,
                     g_buf.data() + 3 * sp.shared_ffn);
        gemm4_q4_g32(lw.sh_up, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     u_buf.data(), u_buf.data() + sp.shared_ffn, u_buf.data() + 2 * sp.shared_ffn,
                     u_buf.data() + 3 * sp.shared_ffn);
        for (int i = 0; i < 4 * sp.shared_ffn; ++i) g_buf[i] = (g_buf[i] / (1.0f + std::exp(-g_buf[i]))) * u_buf[i];
        quantize_x4_g32(g_buf.data(), g_buf.data() + sp.shared_ffn, g_buf.data() + 2 * sp.shared_ffn,
                        g_buf.data() + 3 * sp.shared_ffn, sp.shared_ffn, qx.data(), qx.data() + sp.shared_ffn,
                        qx.data() + 2 * sp.shared_ffn, qx.data() + 3 * sp.shared_ffn, sx.data(),
                        sx.data() + sp.shared_ffn / 32, sx.data() + 2 * (sp.shared_ffn / 32),
                        sx.data() + 3 * (sp.shared_ffn / 32));
        gemm4_q4_g32(lw.sh_down, qx.data(), qx.data() + sp.shared_ffn, qx.data() + 2 * sp.shared_ffn,
                     qx.data() + 3 * sp.shared_ffn, sx.data(), sx.data() + sp.shared_ffn / 32,
                     sx.data() + 2 * (sp.shared_ffn / 32), sx.data() + 3 * (sp.shared_ffn / 32),
                     o_buf.data(), o_buf.data() + sp.d_model, o_buf.data() + 2 * sp.d_model,
                     o_buf.data() + 3 * sp.d_model);
        // Active Top-1 Language Pack FFN (re-quantize h_buf)
        quantize_x4_g32(h_buf.data(), h_buf.data() + sp.d_model, h_buf.data() + 2 * sp.d_model,
                        h_buf.data() + 3 * sp.d_model, sp.d_model, qx.data(), qx.data() + sp.d_model,
                        qx.data() + 2 * sp.d_model, qx.data() + 3 * sp.d_model, sx.data(),
                        sx.data() + sp.d_model / 32, sx.data() + 2 * (sp.d_model / 32),
                        sx.data() + 3 * (sp.d_model / 32));
        gemm4_q4_g32(lw.pk_gate, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     g_buf.data(), g_buf.data() + sp.pack_ffn, g_buf.data() + 2 * sp.pack_ffn,
                     g_buf.data() + 3 * sp.pack_ffn);
        gemm4_q4_g32(lw.pk_up, qx.data(), qx.data() + sp.d_model, qx.data() + 2 * sp.d_model,
                     qx.data() + 3 * sp.d_model, sx.data(), sx.data() + sp.d_model / 32,
                     sx.data() + 2 * (sp.d_model / 32), sx.data() + 3 * (sp.d_model / 32),
                     u_buf.data(), u_buf.data() + sp.pack_ffn, u_buf.data() + 2 * sp.pack_ffn,
                     u_buf.data() + 3 * sp.pack_ffn);
        for (int i = 0; i < 4 * sp.pack_ffn; ++i) g_buf[i] = (g_buf[i] / (1.0f + std::exp(-g_buf[i]))) * u_buf[i];
        quantize_x4_g32(g_buf.data(), g_buf.data() + sp.pack_ffn, g_buf.data() + 2 * sp.pack_ffn,
                        g_buf.data() + 3 * sp.pack_ffn, sp.pack_ffn, qx.data(), qx.data() + sp.pack_ffn,
                        qx.data() + 2 * sp.pack_ffn, qx.data() + 3 * sp.pack_ffn, sx.data(),
                        sx.data() + sp.pack_ffn / 32, sx.data() + 2 * (sp.pack_ffn / 32),
                        sx.data() + 3 * (sp.pack_ffn / 32));
        gemm4_q4_g32(lw.pk_down, qx.data(), qx.data() + sp.pack_ffn, qx.data() + 2 * sp.pack_ffn,
                     qx.data() + 3 * sp.pack_ffn, sx.data(), sx.data() + sp.pack_ffn / 32,
                     sx.data() + 2 * (sp.pack_ffn / 32), sx.data() + 3 * (sp.pack_ffn / 32),
                     h_buf.data(), h_buf.data() + sp.d_model, h_buf.data() + 2 * sp.d_model,
                     h_buf.data() + 3 * sp.d_model);
      }
      // Z-loss O(1) candidate target dot product
      for (int b = 0; b < 4; ++b) {
        float dot = 0.0f;
        const float* hb = h_buf.data() + b * sp.d_model;
        const float* eb = out_emb.data() + (b0 + b) * sp.d_model;
        for (int d = 0; d < sp.d_model; ++d) dot += hb[d] * eb[d];
        checksum += dot;
      }
    }
    return checksum;
  };

  // Warmup + 15 timed single-core runs
  volatile float sink = run_once();
  std::vector<double> times;
  for (int r = 0; r < 15; ++r) {
    auto t0 = std::chrono::steady_clock::now();
    sink += run_once();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(times.begin(), times.end());
  double p50 = times[times.size() / 2];
  double p95 = times[static_cast<size_t>(times.size() * 0.95)];

  // Exact FP16 KV-cache footprint at 256 IME tokens & 575 voice tokens
  double kv_ime_mb = (static_cast<double>(sp.n_layers) * 256.0 * kv_dim * 2.0 * 2.0) / (1024.0 * 1024.0);
  double kv_asr_mb = (static_cast<double>(sp.n_layers) * 575.0 * kv_dim * 2.0 * 2.0) / (1024.0 * 1024.0);
  std::printf("%-10s | %2dL x %3dD (sh=%4d pk=%4d, mHC=%d, %dQ/%dKV) | 32-node Trie: P50=%5.2f ms P95=%5.2f ms | KV(256)=%4.2f MB KV(575)=%4.2f MB | chk=%.1f\n",
              sp.name, sp.n_layers, sp.d_model, sp.shared_ffn, sp.pack_ffn, sp.mhc_streams,
              sp.n_heads, sp.n_kv_heads, p50, p95, kv_ime_mb, kv_asr_mb, static_cast<float>(sink));
}

}  // namespace

int main() {
  std::printf("=== SongyanOmni v10 Single-Core ARM64 NEON (SDOT Q4_G32) 32-Node Candidate-Trie Latency Probe ===\n");
  // Baseline v9_30m equivalent (16L x 384D dense d_ff=1152) for direct reference
  bench_tier({"v9_30m_ref", 16, 384, 6, 2, 64, 1152, 0, 1, 0, 0, 0, 8608});
  // Candidate v10-S presets (target <= 4.0 ms on single-core ARM64)
  bench_tier({"v10_s_14L", 14, 384, 6, 2, 64, 512, 1024, 2, 2, 128, 8192, 24576});
  bench_tier({"v10_s_12L", 12, 384, 6, 2, 64, 384, 896, 2, 2, 128, 8192, 24576});
  // Candidate v10-M presets (target <= 6.0 ms on single-core ARM64)
  bench_tier({"v10_m_16L", 16, 576, 9, 3, 64, 768, 1536, 2, 2, 192, 16384, 24576});
  bench_tier({"v10_m_14L", 14, 512, 8, 2, 64, 640, 1280, 2, 2, 192, 16384, 24576});
  return 0;
}
