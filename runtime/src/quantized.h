#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace songyan {
// The narrow projection uses one scale per row. The wide projection
// groups its output rows so each latent coefficient updates 16 lanes.
struct EnglishDelta {
  template<unsigned Rank> struct Tile {
    float scales[16];
    int8_t weights[Rank][16];
  };
  const int8_t* down = nullptr;
  const float* scales = nullptr;
  const uint8_t* up = nullptr;
  uint32_t rank = 0;

  // An attention head starts on a tile boundary.
  std::size_t row_bytes() const { return sizeof(float) + rank; }
};

struct QMatrix {
  const uint8_t* data = nullptr;        // int8_t* for INT8, packed uint8_t* for INT4-g32
  // A mixed W4 row shares the primary FP16 scales. Its signed bit-pattern
  // offsets occupy the otherwise unused FP32 pointer slot.
  union {
    const float* scales = nullptr;      // [rows] for INT8, [rows * (cols / group_size)] for INT4-g32 (fp32)
    const int8_t* scale_delta;
  };
  const uint16_t* scales_f16 = nullptr; // [rows * (cols / group_size)] for INT4-g32 (fp16)
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t group_size = 32;
  bool is_int4 = false;
  bool has_scale_delta = false;
  EnglishDelta english{};
  void unpack_group32_row(uint32_t index, float* dst) const;
};

template<uint32_t Dim>
struct QuantQuery {
  explicit QuantQuery(const float* src);
  const float* values;
  int8_t q[Dim];
  float scale[Dim / 32];
};

template<uint32_t Dim>
struct Q8G32 {
  static_assert(Dim == 64 || Dim == 128);
  int8_t q[Dim];
  uint16_t scale[Dim / 32];
  void store(const float* src);
  float dot(const QuantQuery<Dim>& query) const;
  void accumulate(float* out, float weight) const;
};

struct SpeechQ4G32 {
  uint8_t q[32];
  uint16_t scale[2];
  void store(const float* src);
  float dot(const QuantQuery<64>& query) const;
  void accumulate(float* out, float weight) const;
};

// Synchronous ranges use the projection workers. A competing inference
// session runs its own range inline instead of waiting on the shared pool.
using ChunkFn = void (*)(void*, uint32_t, uint32_t);
void parallel_chunks(uint32_t count, uint32_t grain, ChunkFn run, void* context);

template<class Fn>
inline void parallel_chunks(uint32_t count, uint32_t grain, Fn run) {
  if (count < 2*grain) return run(0, count);
  parallel_chunks(count, grain, [](void* ctx, uint32_t first, uint32_t end) {
    (*static_cast<Fn*>(ctx))(first, end);
  }, &run);
}

struct QuantScratch {
  std::vector<int8_t> q, pack;
  std::vector<float> scales;
  float single_scale = 1.f;
  void multiply(const QMatrix& m, const float* x, float* y, uint32_t batch = 1);
  void prefill(const QMatrix& m, const float* x, float* y, uint32_t batch);

 private:
  void project(const QMatrix& m, const float* x, float* y, uint32_t batch);
};

struct Rank8Delta {
  const int8_t *down = nullptr, *up = nullptr;
  const uint16_t *down_scales = nullptr, *up_scales = nullptr;
  void add(const QuantScratch& scratch, const QMatrix& base, const float* x, float* y,
           uint32_t batch, uint32_t first = 0) const;
};

}  // namespace songyan
