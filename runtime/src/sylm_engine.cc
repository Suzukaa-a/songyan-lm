// Zero-dependency C++20 + ARM NEON (vdotq_s32) dual-mode inference runtime for SongyanLM.
// Supports both .sylm v1 (INT8) and .sylm v2 (Native QAT-INT4 group-32 + Causal Conv1d + QK-Norm).
// Designed for static linking into songyan-ios (RimeKit) and songyan-android (libsongyan_rime.so).

#include "quantized.h"
#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
#include "songyan_lm.h"
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <thread>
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
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#elif defined(__linux__)
#include <cerrno>
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#if !defined(__ARM_FEATURE_DOTPROD)
#define SYLM_RUNTIME_DOTPROD 1
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
#define SYLM_RUNTIME_I8MM 1
#endif
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#if !defined(__ARM_FEATURE_DOTPROD)
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#define SYLM_RUNTIME_DOTPROD 1
#endif
#if !defined(__ARM_FEATURE_MATMUL_INT8)
#ifndef HWCAP2_I8MM
#define HWCAP2_I8MM (1 << 13)
#endif
#define SYLM_RUNTIME_I8MM 1
#endif
#endif

namespace {

#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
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
#endif

inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
  __fp16 f;
  std::memcpy(&f, &h, sizeof(f));
  return static_cast<float>(f);
#else
  uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FF;
      bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

inline float read_scale(const songyan::QMatrix& mat, size_t i) {
  if (!mat.scales_f16) return mat.scales[i];
  uint16_t bits = mat.scales_f16[i];
  if (mat.has_scale_delta) bits = uint16_t(bits + mat.scale_delta[i]);
  return fp16_to_fp32(bits);
}

inline uint16_t fp32_to_fp16(float x) {
#if defined(__aarch64__) || defined(_M_ARM64)
  __fp16 f = static_cast<__fp16>(x);
  uint16_t h;
  std::memcpy(&h, &f, sizeof(h));
  return h;
#else
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_m = (mant + (1u << (shift - 1))) >> shift;
    return static_cast<uint16_t>(sign | half_m);
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite FP16
  }
  uint32_t half_m = (mant + 0x1000u) >> 13;
  if (half_m == 0x400u) {
    half_m = 0;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
#endif
}

using songyan::QMatrix;

#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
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

#endif

inline float quantize_act(const float* x, int8_t* qx, uint32_t n) {
#if defined(__aarch64__)
  float32x4_t vmax0 = vdupq_n_f32(0.0f);
  float32x4_t vmax1 = vdupq_n_f32(0.0f);
  float32x4_t vmax2 = vdupq_n_f32(0.0f);
  float32x4_t vmax3 = vdupq_n_f32(0.0f);
  uint32_t i = 0;
  for (; i + 16 <= n; i += 16) {
    vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + i)));
    vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + i + 4)));
    vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(x + i + 8)));
    vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(x + i + 12)));
  }
  float max_abs = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
  for (; i < n; ++i) {
    float a = std::fabs(x[i]);
    if (a > max_abs) max_abs = a;
  }
  float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
  float inv = 1.0f / scale;
  float32x4_t vinv = vdupq_n_f32(inv);
  int8x16_t vmin8 = vdupq_n_s8(-127);
  int8x16_t vmax8 = vdupq_n_s8(127);
  i = 0;
  for (; i + 16 <= n; i += 16) {
    int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), vinv));
    int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv));
    int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), vinv));
    int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), vinv));
    int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
    int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
    int8x16_t q8 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
    q8 = vminq_s8(vmaxq_s8(q8, vmin8), vmax8);
    vst1q_s8(qx + i, q8);
  }
  for (; i < n; ++i) {
    int v = static_cast<int>(std::lrintf(x[i] * inv));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    qx[i] = static_cast<int8_t>(v);
  }
  return scale;
#else
  float max_abs = 0.0f;
  for (uint32_t i = 0; i < n; ++i) {
    float a = std::fabs(x[i]);
    if (a > max_abs) max_abs = a;
  }
  float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
  float inv = 1.0f / scale;
  for (uint32_t i = 0; i < n; ++i) {
    int v = static_cast<int>(std::lrintf(x[i] * inv));
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    qx[i] = static_cast<int8_t>(v);
  }
  return scale;
#endif
}

#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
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

#endif

// Low-jitter persistent thread pool for 18M-50M CPU GEMM/GEMV parallelization.
// Workers spin briefly between layers (zero OS wakeup jitter inside a forward pass) then park on a
// condition variable so idle keyboard sessions consume zero CPU/battery.
class SylmThreadPool {
 public:
  static SylmThreadPool& instance() {
    static SylmThreadPool* pool = new SylmThreadPool();
    return *pool;
  }

  uint32_t num_threads() const { return num_threads_; }

  template <typename Fn>
  void parallel_for_chunks(uint32_t total_units, uint32_t min_units_per_thread,
                           uint32_t max_threads, Fn&& fn) {
    uint32_t cap = std::min(num_threads_, max_threads);
    if (cap <= 1 || total_units < min_units_per_thread * 2 || in_worker_) {
      fn(0, total_units);
      return;
    }
    uint32_t active = std::min(cap, total_units / min_units_per_thread);
    if (active <= 1) {
      fn(0, total_units);
      return;
    }
    // Lock-free guard so concurrent sessions never race on the shared pool; a second concurrent
    // caller simply executes inline without blocking or corrupting the active dispatch.
    if (busy_.test_and_set(std::memory_order_acquire)) {
      fn(0, total_units);
      return;
    }
    struct BusyGuard {
      std::atomic_flag& flag;
      ~BusyGuard() { flag.clear(std::memory_order_release); }
    } guard{busy_};
    struct Ctx {
      uint32_t total;
      uint32_t active;
      std::remove_reference_t<Fn>* fn;
    } ctx{total_units, active, &fn};
    dispatch(
        active,
        [](void* raw, uint32_t tid) {
          const auto* c = static_cast<const Ctx*>(raw);
          uint32_t begin = (c->total * tid) / c->active;
          uint32_t end = (c->total * (tid + 1)) / c->active;
          if (begin < end) (*c->fn)(begin, end);
        },
        &ctx);
  }

  template <typename Fn>
  void parallel_for_chunks(uint32_t total_units, uint32_t min_units_per_thread, Fn&& fn) {
    parallel_for_chunks(total_units, min_units_per_thread, num_threads_, std::forward<Fn>(fn));
  }

 private:
  using TaskFn = void (*)(void*, uint32_t);
  static inline thread_local bool in_worker_ = false;
  uint32_t num_threads_ = 1;
  std::vector<std::thread> workers_;
  std::atomic<uint64_t> epoch_{0};
  std::atomic<uint32_t> active_threads_{0};
  std::atomic<uint32_t> done_count_{0};
  // Epoch for which each chunk was last claimed. A chunk runs exactly once per epoch, by
  // whichever thread (worker or dispatcher) claims it first.
  static constexpr uint32_t kMaxThreads = 8;
  std::atomic<uint64_t> claimed_epoch_[kMaxThreads] = {};
#if defined(__APPLE__)
  qos_class_t creator_qos_ = qos_class_self();
#elif defined(__linux__)
  int creator_nice_ = 0;
#endif
  // How long the dispatching thread waits for workers to start before running their chunks.
  static constexpr std::chrono::microseconds kWorkerWaitBudget{2000};
  std::atomic<uint32_t> sleeping_count_{0};
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  TaskFn current_fn_ = nullptr;
  void* current_ctx_ = nullptr;
  std::mutex wake_mu_;
  std::condition_variable wake_cv_;

  SylmThreadPool() {
    uint32_t n = std::min(resolve_thread_count(), kMaxThreads);
    num_threads_ = n;
#if defined(__linux__)
    // Linux nice values are per thread; capture the engine thread's so workers match it.
    errno = 0;
    const int nice_val = getpriority(PRIO_PROCESS, 0);
    creator_nice_ = (errno == 0) ? nice_val : 0;
#endif
    if (n <= 1) return;
    workers_.reserve(n - 1);
    for (uint32_t tid = 1; tid < n; ++tid) {
      workers_.emplace_back([this, tid]() { worker_loop(tid); });
      workers_.back().detach();
    }
  }

  static uint32_t resolve_thread_count() {
    if (const char* env = std::getenv("SYLM_NUM_THREADS")) {
      int v = std::atoi(env);
      if (v >= 1 && v <= 8) return static_cast<uint32_t>(v);
    }
#if defined(__APPLE__)
    // Prefer performance core count on Apple Silicon / iOS so E-cores don't bottleneck barriers.
    int pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &sz, nullptr, 0) == 0 && pcores > 0) {
      return std::min(4u, static_cast<uint32_t>(pcores));
    }
#endif
    unsigned hw = std::thread::hardware_concurrency();
#if defined(__ANDROID__) && defined(SONGYAN_QUANT_KERNELS_ONLY)
    // Speech runs off the UI thread and uses larger projections than typing.
    // One caller and one worker can share them even with two CPUs available.
    if (hw == 2) return 2;
#endif
    if (hw <= 2) return 1;
    // Cap at 4 threads: 18M-50M models saturate memory bandwidth around 3-4 P-cores on mobile.
    return std::min(4u, std::max(2u, hw / 2));
  }

  static inline void cpu_yield() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
  }

  bool try_claim(uint32_t tid, uint64_t epoch) {
    uint64_t prev = claimed_epoch_[tid].load(std::memory_order_acquire);
    while (prev < epoch) {
      if (claimed_epoch_[tid].compare_exchange_weak(prev, epoch, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  void dispatch(uint32_t active, TaskFn fn, void* ctx) {
    current_fn_ = fn;
    current_ctx_ = ctx;
    active_threads_.store(active, std::memory_order_relaxed);
    done_count_.store(0, std::memory_order_relaxed);
    const uint64_t next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
    // Chunks beyond `active` have no work this epoch; mark them taken so a late worker that
    // wakes for this epoch can never claim one after the dispatch returned.
    for (uint32_t tid = active; tid < num_threads_; ++tid) {
      claimed_epoch_[tid].store(next_epoch, std::memory_order_relaxed);
    }
    // seq_cst store paired with worker's seq_cst fetch_add on sleeping_count_ prevents lost wakeups.
    epoch_.store(next_epoch, std::memory_order_seq_cst);
    if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(wake_mu_);
      wake_cv_.notify_all();
    }
    // Main thread executes chunk 0 immediately.
    fn(ctx, 0);
    // Wait briefly for workers; if one has not even started its chunk by then (preempted,
    // parked on a slow core, or deprioritised), run the unclaimed chunks here instead of letting
    // a keystroke wait on the scheduler.
    const uint32_t wait_chunks = active - 1;
    const auto deadline = std::chrono::steady_clock::now() + kWorkerWaitBudget;
    uint32_t spins = 0;
    bool stole = false;
    while (done_count_.load(std::memory_order_acquire) < wait_chunks) {
      if (!stole && (++spins & 63) == 0 && std::chrono::steady_clock::now() >= deadline) {
        stole = true;
        for (uint32_t tid = 1; tid < active; ++tid) {
          if (try_claim(tid, next_epoch)) {
            fn(ctx, tid);
            done_count_.fetch_add(1, std::memory_order_release);
          }
        }
        continue;
      }
      // Chunks still outstanding after stealing are running on workers; yield to them.
      if (stole) {
        std::this_thread::yield();
      } else {
        cpu_yield();
      }
    }
    current_fn_ = nullptr;
    current_ctx_ = nullptr;
  }

  void set_worker_priority() const {
#if defined(__APPLE__)
    // Workers sit on the keystroke latency path; never let them run below the engine thread's
    // QoS, and at least user-initiated even when created from a lower-QoS thread.
    qos_class_t qos = QOS_CLASS_USER_INITIATED;
    if (creator_qos_ > qos) qos = creator_qos_;
    pthread_set_qos_class_self_np(qos, 0);
#elif defined(__linux__)
    setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), creator_nice_);
#endif
  }

  void worker_loop(uint32_t tid) {
    in_worker_ = true;
    set_worker_priority();
    uint64_t seen = 0;
    for (;;) {
      uint64_t cur = epoch_.load(std::memory_order_acquire);
      if (cur == seen) {
#if defined(__ANDROID__) && defined(__aarch64__) && \
    defined(SONGYAN_QUANT_KERNELS_ONLY) && !defined(SONGYAN_KEYBOARD_ONLY)
        // ARM YIELD may finish before the next speech projection is ready.
        // Keep the existing poll budget on slower cores.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(20);
        int polls = 4000;
#else
        constexpr int polls = 4000;
#endif
        bool woke = false;
        for (int s = 0; s < polls; ++s) {
          cpu_yield();
          cur = epoch_.load(std::memory_order_acquire);
          if (cur != seen) {
            woke = true;
            break;
          }
#if defined(__ANDROID__) && defined(__aarch64__) && \
    defined(SONGYAN_QUANT_KERNELS_ONLY) && !defined(SONGYAN_KEYBOARD_ONLY)
          if (s+1 == polls && std::chrono::steady_clock::now() < deadline) polls += 128;
#endif
        }
        if (!woke) {
          std::unique_lock<std::mutex> lk(wake_mu_);
          sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
          wake_cv_.wait(lk, [&]() { return epoch_.load(std::memory_order_seq_cst) != seen; });
          sleeping_count_.fetch_sub(1, std::memory_order_relaxed);
          cur = epoch_.load(std::memory_order_acquire);
        }
      }
      seen = cur;
      // A successful claim for epoch `cur` proves that dispatch is still waiting on this chunk,
      // so current_fn_/current_ctx_ still belong to it.
      if (try_claim(tid, cur)) {
        current_fn_(current_ctx_, tid);
        done_count_.fetch_add(1, std::memory_order_release);
      }
    }
  }
};

#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
// Flipping the nibble sign bit converts offset binary to two's complement.
// Keep the sign in bit 7 and remove the factor of 16 after the integer dot.
__attribute__((target("dotprod"))) inline int32x4_t dot_q4_shifted(const uint8_t* w,
                                                                     const int8_t* x) {
  const auto packed = veorq_u8(vld1q_u8(w), vdupq_n_u8(0x88));
  const auto lo = vreinterpretq_s8_u8(vshlq_n_u8(packed, 4));
  const auto hi = vreinterpretq_s8_u8(vandq_u8(packed, vdupq_n_u8(0xf0)));
  const auto acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(x));
  return vdotq_s32(acc, hi, vld1q_s8(x + 16));
}

__attribute__((target("dotprod"))) inline float32x2_t accumulate_q4_groups(
    float32x2_t sums, const uint8_t* w, const int8_t* q, uint16x4_t bits) {
  const auto a = dot_q4_shifted(w, q);
  const auto b = dot_q4_shifted(w + 16, q + 32);
  const auto c = dot_q4_shifted(w + 32, q + 64);
  const auto d = dot_q4_shifted(w + 48, q + 96);
  const auto dots = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
  const auto f = vcvtq_n_f32_s32(dots, 4);
  const auto s = vcvt_f32_f16(vreinterpret_f16_u16(bits));
  // The causal prefill kernel uses the same even/odd accumulation order.
  sums = vfma_f32(sums, vget_low_f32(f), vget_low_f32(s));
  return vfma_f32(sums, vget_high_f32(f), vget_high_f32(s));
}

__attribute__((target("dotprod"))) inline float dot_q4_four_groups(
    const uint8_t* w, const QMatrix& mat, size_t base, const int8_t* x, float scale, uint32_t cols) {
  const uint16_t* scales = mat.scales_f16 + base;
  float32x2_t sums = vdup_n_f32(0.f);
  if (mat.has_scale_delta) {
    // Widen eight signed differences in registers and reconstruct the exact
    // half bits before conversion. No expanded copy outlives the dot product.
    const auto* delta = mat.scale_delta + base;
    uint32_t k = 0;
    for (; k + 256 <= cols; k += 256) {
      const auto bits = vreinterpretq_s16_u16(vld1q_u16(scales + k / 32));
      const auto mixed = vreinterpretq_u16_s16(vaddw_s8(bits, vld1_s8(delta + k / 32)));
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vget_low_u16(mixed));
      sums = accumulate_q4_groups(sums, w + k / 2 + 64, x + k + 128, vget_high_u16(mixed));
    }
    if (k < cols) {
      int8x8_t tail = vdup_n_s8(0);
      std::memcpy(&tail, delta + k / 32, 4);
      const auto bits = vreinterpret_s16_u16(vld1_u16(scales + k / 32));
      const auto mixed = vadd_s16(bits, vget_low_s16(vmovl_s8(tail)));
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vreinterpret_u16_s16(mixed));
    }
  } else {
    for (uint32_t k = 0; k < cols; k += 128)
      sums = accumulate_q4_groups(sums, w + k / 2, x + k, vld1_u16(scales + k / 32));
  }
  return vaddv_f32(sums) * scale;
}
#endif


#if defined(SYLM_RUNTIME_DOTPROD)
inline bool cpu_has_dotprod() {
  static const bool has_dp = [] {
#if defined(__APPLE__)
    // A13 and A14 have SDOT without I8MM, and the generic iOS target enables neither.
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr, 0) == 0 && value != 0;
#else
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
  }();
  return has_dp;
}

__attribute__((target("dotprod"))) inline float dot_q8_row_dotprod(
    const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale, uint32_t cols) {
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
    acc1 = vdotq_s32(acc1, vld1q_s8(w_row + i + 16), vld1q_s8(qx + i + 16));
  }
  for (; i + 16 <= cols; i += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
}

__attribute__((target("dotprod"))) inline void dot_q8_2rows_dotprod(
    const int8_t* w0, float s0, const int8_t* w1, float s1, const int8_t* qx, float x_scale,
    uint32_t cols, float* o0, float* o1) {
  int32x4_t a00 = vdupq_n_s32(0);
  int32x4_t a01 = vdupq_n_s32(0);
  int32x4_t a10 = vdupq_n_s32(0);
  int32x4_t a11 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    int8x16_t x0 = vld1q_s8(qx + i);
    int8x16_t x1 = vld1q_s8(qx + i + 16);
    a00 = vdotq_s32(a00, vld1q_s8(w0 + i), x0);
    a01 = vdotq_s32(a01, vld1q_s8(w0 + i + 16), x1);
    a10 = vdotq_s32(a10, vld1q_s8(w1 + i), x0);
    a11 = vdotq_s32(a11, vld1q_s8(w1 + i + 16), x1);
  }
  for (; i + 16 <= cols; i += 16) {
    int8x16_t x0 = vld1q_s8(qx + i);
    a00 = vdotq_s32(a00, vld1q_s8(w0 + i), x0);
    a10 = vdotq_s32(a10, vld1q_s8(w1 + i), x0);
  }
  int32_t sum0 = vaddvq_s32(vaddq_s32(a00, a01));
  int32_t sum1 = vaddvq_s32(vaddq_s32(a10, a11));
  for (; i < cols; ++i) {
    sum0 += static_cast<int32_t>(w0[i]) * static_cast<int32_t>(qx[i]);
    sum1 += static_cast<int32_t>(w1[i]) * static_cast<int32_t>(qx[i]);
  }
  *o0 = static_cast<float>(sum0) * (s0 * x_scale);
  *o1 = static_cast<float>(sum1) * (s1 * x_scale);
}

__attribute__((target("dotprod"))) inline float dot_q4_g32_row_dotprod(
    const uint8_t* w_row, const QMatrix& mat, size_t base, const int8_t* qx,
    float x_scale, uint32_t cols) {
  if (mat.scales_f16 && cols % 128 == 0)
    return dot_q4_four_groups(w_row, mat, base, qx, x_scale, cols);
  const uint32_t n_groups = cols / 32;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum0 = 0.0f;
  float row_sum1 = 0.0f;
  uint32_t g = 0;
  for (; g + 1 < n_groups; g += 2) {
    uint8x16_t p0 = vld1q_u8(w_row + g * 16);
    uint8x16_t p1 = vld1q_u8(w_row + (g + 1) * 16);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(qx + g * 32));
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(qx + (g + 1) * 32));
    acc0 = vdotq_s32(acc0, w0_hi, vld1q_s8(qx + g * 32 + 16));
    acc1 = vdotq_s32(acc1, w1_hi, vld1q_s8(qx + (g + 1) * 32 + 16));

    row_sum0 += static_cast<float>(vaddvq_s32(acc0)) * read_scale(mat, base + g);
    row_sum1 += static_cast<float>(vaddvq_s32(acc1)) * read_scale(mat, base + g + 1);
  }
  for (; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(qx + g * 32));
    acc = vdotq_s32(acc, w_hi, vld1q_s8(qx + g * 32 + 16));
    row_sum0 += static_cast<float>(vaddvq_s32(acc)) * read_scale(mat, base + g);
  }
  return (row_sum0 + row_sum1) * x_scale;
}
#endif

inline float dot_q8_row(const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale,
                        const float* x_fp32, uint32_t cols) {
#if defined(__ARM_FEATURE_DOTPROD)
  (void)x_fp32;
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
    acc1 = vdotq_s32(acc1, vld1q_s8(w_row + i + 16), vld1q_s8(qx + i + 16));
  }
  for (; i + 16 <= cols; i += 16) {
    acc0 = vdotq_s32(acc0, vld1q_s8(w_row + i), vld1q_s8(qx + i));
  }
  int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#elif defined(__ARM_NEON)
  (void)x_fp32;
  int32x4_t acc0 = vdupq_n_s32(0);
  int32x4_t acc1 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 15 < cols; i += 16) {
    int8x16_t vw = vld1q_s8(w_row + i);
    int8x16_t vx = vld1q_s8(qx + i);
    int16x8_t p_lo = vmull_s8(vget_low_s8(vw), vget_low_s8(vx));
    int16x8_t p_hi = vmull_s8(vget_high_s8(vw), vget_high_s8(vx));
    acc0 = vpadalq_s16(acc0, p_lo);
    acc1 = vpadalq_s16(acc1, p_hi);
  }
  int32x4_t acc_sum = vaddq_s32(acc0, acc1);
#if defined(__aarch64__)
  int32_t sum = vaddvq_s32(acc_sum);
#else
  int32x2_t pair = vadd_s32(vget_low_s32(acc_sum), vget_high_s32(acc_sum));
  pair = vpadd_s32(pair, pair);
  int32_t sum = vget_lane_s32(pair, 0);
#endif
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#elif defined(__AVX2__)
  (void)x_fp32;
  const __m256i ones16 = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  uint32_t i = 0;
  for (; i + 32 <= cols; i += 32) {
    __m256i vw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_row + i));
    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + i));
    __m256i aw = _mm256_sign_epi8(vw, vw);
    __m256i sx = _mm256_sign_epi8(vx, vw);
    __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones16));
  }
  __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  s4 = _mm_hadd_epi32(s4, s4);
  s4 = _mm_hadd_epi32(s4, s4);
  int32_t sum = _mm_cvtsi128_si32(s4);
  for (; i < cols; ++i) {
    sum += static_cast<int32_t>(w_row[i]) * static_cast<int32_t>(qx[i]);
  }
  return static_cast<float>(sum) * (w_scale * x_scale);
#else
  (void)qx;
  (void)x_scale;
  float sum = 0.0f;
  for (uint32_t i = 0; i < cols; ++i) {
    sum += static_cast<float>(w_row[i]) * x_fp32[i];
  }
  return sum * w_scale;
#endif
}

// High-speed ARM NEON Group-32 INT4 GEMV (vdotq_s32 on ARMv8.2+ dotprod, vmull_s8 on ARMv8.0).
inline float dot_q4_g32_row(const uint8_t* w_row, const QMatrix& mat, size_t base,
                            const int8_t* qx, float x_scale,
                            const float* x_fp32, uint32_t cols) {
  const uint32_t n_groups = cols / 32;
#if defined(__ARM_FEATURE_DOTPROD)
  (void)x_fp32;
  if (mat.scales_f16 && cols % 128 == 0)
    return dot_q4_four_groups(w_row, mat, base, qx, x_scale, cols);
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum0 = 0.0f;
  float row_sum1 = 0.0f;
  uint32_t g = 0;
  for (; g + 1 < n_groups; g += 2) {
    uint8x16_t p0 = vld1q_u8(w_row + g * 16);
    uint8x16_t p1 = vld1q_u8(w_row + (g + 1) * 16);
    int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
    int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
    int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
    int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

    int32x4_t acc0 = vdotq_s32(vdupq_n_s32(0), w0_lo, vld1q_s8(qx + g * 32));
    int32x4_t acc1 = vdotq_s32(vdupq_n_s32(0), w1_lo, vld1q_s8(qx + (g + 1) * 32));
    acc0 = vdotq_s32(acc0, w0_hi, vld1q_s8(qx + g * 32 + 16));
    acc1 = vdotq_s32(acc1, w1_hi, vld1q_s8(qx + (g + 1) * 32 + 16));

    row_sum0 += static_cast<float>(vaddvq_s32(acc0)) * read_scale(mat, base + g);
    row_sum1 += static_cast<float>(vaddvq_s32(acc1)) * read_scale(mat, base + g + 1);
  }
  for (; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w_lo, vld1q_s8(qx + g * 32));
    acc = vdotq_s32(acc, w_hi, vld1q_s8(qx + g * 32 + 16));
    row_sum0 += static_cast<float>(vaddvq_s32(acc)) * read_scale(mat, base + g);
  }
  return (row_sum0 + row_sum1) * x_scale;
#elif defined(__ARM_NEON)
  (void)x_fp32;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    uint8x16_t packed = vld1q_u8(w_row + g * 16);
    int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask0f)), bias8);
    int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), bias8);
    int8x16_t x_lo = vld1q_s8(qx + g * 32);
    int8x16_t x_hi = vld1q_s8(qx + g * 32 + 16);
    int16x8_t p0 = vmull_s8(vget_low_s8(w_lo), vget_low_s8(x_lo));
    int16x8_t p1 = vmull_s8(vget_high_s8(w_lo), vget_high_s8(x_lo));
    p0 = vmlal_s8(p0, vget_low_s8(w_hi), vget_low_s8(x_hi));
    p1 = vmlal_s8(p1, vget_high_s8(w_hi), vget_high_s8(x_hi));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
#if defined(__aarch64__)
    int32_t gsum = vaddvq_s32(acc);
#else
    int32x2_t pair = vadd_s32(vget_low_s32(acc), vget_high_s32(acc));
    pair = vpadd_s32(pair, pair);
    int32_t gsum = vget_lane_s32(pair, 0);
#endif
    row_sum += static_cast<float>(gsum) * read_scale(mat, base + g);
  }
  return row_sum * x_scale;
#elif defined(__AVX2__)
  (void)x_fp32;
  const __m128i mask0f = _mm_set1_epi8(0x0F);
  const __m256i bias8 = _mm256_set1_epi8(8);
  const __m256i ones16 = _mm256_set1_epi16(1);
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w_row + g * 16));
    __m128i lo = _mm_and_si128(packed, mask0f);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);
    __m256i w32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), bias8);
    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx + g * 32));
    __m256i aw = _mm256_sign_epi8(w32, w32);
    __m256i sx = _mm256_sign_epi8(x32, w32);
    __m256i acc = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones16);
    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s4 = _mm_hadd_epi32(s4, s4);
    s4 = _mm_hadd_epi32(s4, s4);
    row_sum += static_cast<float>(_mm_cvtsi128_si32(s4)) * read_scale(mat, base + g);
  }
  return row_sum * x_scale;
#else
  (void)qx;
  (void)x_scale;
  float row_sum = 0.0f;
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint8_t* p = w_row + g * 16;
    const float* xg = x_fp32 + g * 32;
    float gsum = 0.0f;
    for (uint32_t j = 0; j < 16; ++j) {
      int w_lo = static_cast<int>(p[j] & 0x0F) - 8;
      int w_hi = static_cast<int>(p[j] >> 4) - 8;
      gsum += static_cast<float>(w_lo) * xg[j] + static_cast<float>(w_hi) * xg[j + 16];
    }
    row_sum += gsum * read_scale(mat, base + g);
  }
  return row_sum;
#endif
}

inline void matvec_q_prequant(const QMatrix& mat, const float* x, const int8_t* qx, float x_scale,
                              float* out) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
#if defined(SYLM_RUNTIME_DOTPROD)
  const bool use_dp = cpu_has_dotprod();
#endif
  auto run_range = [&](uint32_t r_begin, uint32_t r_end) {
    if (mat.is_int4) {
      const uint32_t n_groups = C / 32;
      const size_t row_bytes = C / 2;
#if defined(SYLM_RUNTIME_DOTPROD)
      if (use_dp) {
        for (uint32_t r = r_begin; r < r_end; ++r) {
          if (r + 2 < r_end) {
            __builtin_prefetch(mat.data + static_cast<size_t>(r + 2) * row_bytes, 0, 1);
          }
          const size_t base = size_t(r) * n_groups;
          out[r] = dot_q4_g32_row_dotprod(mat.data + static_cast<size_t>(r) * row_bytes, mat, base,
                                          qx, x_scale, C);
        }
        return;
      }
#endif
      for (uint32_t r = r_begin; r < r_end; ++r) {
        if (r + 2 < r_end) {
          __builtin_prefetch(mat.data + static_cast<size_t>(r + 2) * row_bytes, 0, 1);
        }
        const size_t base = size_t(r) * n_groups;
        out[r] = dot_q4_g32_row(mat.data + static_cast<size_t>(r) * row_bytes, mat, base, qx,
                                x_scale, x, C);
      }
    } else {
      const int8_t* idata = reinterpret_cast<const int8_t*>(mat.data);
#if defined(SYLM_RUNTIME_DOTPROD)
      if (use_dp) {
        uint32_t r = r_begin;
        for (; r + 1 < r_end; r += 2) {
          dot_q8_2rows_dotprod(idata + static_cast<size_t>(r) * C, mat.scales[r],
                               idata + static_cast<size_t>(r + 1) * C, mat.scales[r + 1], qx,
                               x_scale, C, &out[r], &out[r + 1]);
        }
        for (; r < r_end; ++r) {
          out[r] =
              dot_q8_row_dotprod(idata + static_cast<size_t>(r) * C, mat.scales[r], qx, x_scale, C);
        }
        return;
      }
#endif
      for (uint32_t r = r_begin; r < r_end; ++r) {
        out[r] = dot_q8_row(idata + static_cast<size_t>(r) * C, mat.scales[r], qx, x_scale, x, C);
      }
    }
  };
  // Parallelize single-token GEMV only on large matrices where memory streaming amortizes the barrier.
  const uint64_t work = static_cast<uint64_t>(R) * C;
  if (work >= 600000ULL && R >= 256) {
    uint32_t max_t = (work >= 1200000ULL) ? 4u : 2u;
    SylmThreadPool::instance().parallel_for_chunks(R, 128, max_t, run_range);
  } else {
    run_range(0, R);
  }
}

inline float matvec_q(const QMatrix& mat, const float* x, int8_t* qx_scratch, float* out) {
  float x_scale = 1.0f;
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
  x_scale = quantize_act(x, qx_scratch, mat.cols);
#endif
  matvec_q_prequant(mat, x, qx_scratch, x_scale, out);
  return x_scale;
}

#if defined(SYLM_RUNTIME_DOTPROD)
__attribute__((target("dotprod"))) inline void dot_q4_u8_4x_dotprod(
    const int8_t* w_u, const float* ws_u, uint32_t n_groups, const int8_t* qx0, const int8_t* qx1,
    const int8_t* qx2, const int8_t* qx3, const float* xs4, float* o0, float* o1, float* o2,
    float* o3) {
  const int32x4_t zero = vdupq_n_s32(0);
  float32x4_t facc = vdupq_n_f32(0.0f);
  for (uint32_t g = 0; g < n_groups; ++g) {
    const uint32_t off = g * 32;
    int8x16_t w_lo = vld1q_s8(w_u + off);
    int8x16_t w_hi = vld1q_s8(w_u + off + 16);
    int32x4_t a0 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx0 + off)), w_hi, vld1q_s8(qx0 + off + 16));
    int32x4_t a1 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx1 + off)), w_hi, vld1q_s8(qx1 + off + 16));
    int32x4_t a2 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx2 + off)), w_hi, vld1q_s8(qx2 + off + 16));
    int32x4_t a3 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx3 + off)), w_hi, vld1q_s8(qx3 + off + 16));
    int32x4_t s4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
    facc = vmlaq_n_f32(facc, vcvtq_f32_s32(s4), ws_u[g]);
  }
  facc = vmulq_f32(facc, vld1q_f32(xs4));
  *o0 = vgetq_lane_f32(facc, 0);
  *o1 = vgetq_lane_f32(facc, 1);
  *o2 = vgetq_lane_f32(facc, 2);
  *o3 = vgetq_lane_f32(facc, 3);
}

__attribute__((target("dotprod"))) inline void dot_q8_4x_dotprod(
    const int8_t* w_row, float w_scale, uint32_t cols, const int8_t* qx0, const int8_t* qx1,
    const int8_t* qx2, const int8_t* qx3, const float* xs4, float* o0, float* o1, float* o2,
    float* o3) {
  int32x4_t a0 = vdupq_n_s32(0);
  int32x4_t a1 = vdupq_n_s32(0);
  int32x4_t a2 = vdupq_n_s32(0);
  int32x4_t a3 = vdupq_n_s32(0);
  uint32_t i = 0;
  for (; i + 16 <= cols; i += 16) {
    int8x16_t vw = vld1q_s8(w_row + i);
    a0 = vdotq_s32(a0, vw, vld1q_s8(qx0 + i));
    a1 = vdotq_s32(a1, vw, vld1q_s8(qx1 + i));
    a2 = vdotq_s32(a2, vw, vld1q_s8(qx2 + i));
    a3 = vdotq_s32(a3, vw, vld1q_s8(qx3 + i));
  }
  int32x4_t s4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
  float32x4_t fout = vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(s4), w_scale), vld1q_f32(xs4));
  *o0 = vgetq_lane_f32(fout, 0);
  *o1 = vgetq_lane_f32(fout, 1);
  *o2 = vgetq_lane_f32(fout, 2);
  *o3 = vgetq_lane_f32(fout, 3);
  for (; i < cols; ++i) {
    float wf = static_cast<float>(w_row[i]) * w_scale;
    *o0 += wf * static_cast<float>(qx0[i]) * xs4[0];
    *o1 += wf * static_cast<float>(qx1[i]) * xs4[1];
    *o2 += wf * static_cast<float>(qx2[i]) * xs4[2];
    *o3 += wf * static_cast<float>(qx3[i]) * xs4[3];
  }
}
#endif

#if defined(__ARM_FEATURE_MATMUL_INT8)
inline bool cpu_has_i8mm() { return true; }
#elif defined(SYLM_RUNTIME_I8MM)
inline bool cpu_has_i8mm() {
  static const bool has_i8mm = []() {
#if defined(__APPLE__)
    int val = 0;
    size_t sz = sizeof(val);
    return (sysctlbyname("hw.optional.arm.FEAT_I8MM", &val, &sz, nullptr, 0) == 0 && val != 0);
#elif defined(__linux__)
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#else
    return false;
#endif
  }();
  return has_i8mm;
}
#endif

// The speech encoder and decoder both reduce 5120-wide feed-forward states.
// Size group scales with the same bound as the unpacked weights.
[[maybe_unused]] constexpr uint32_t kMaxBatchedCols = 5120;
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
#if defined(SYLM_RUNTIME_I8MM)
#define SYLM_I8MM_ATTR __attribute__((target("i8mm")))
#else
#define SYLM_I8MM_ATTR
#endif

inline void pack_activations_i8mm(const int8_t* qx_all, uint32_t N, uint32_t C, int8_t* xpack) {
  const uint32_t n_pairs = N / 2;
  const uint32_t n_blocks = C / 8;
  for (uint32_t p = 0; p < n_pairs; ++p) {
    const int8_t* q0 = qx_all + static_cast<size_t>(2 * p) * C;
    const int8_t* q1 = q0 + C;
    int8_t* dst = xpack + static_cast<size_t>(p) * 2 * C;
    for (uint32_t k = 0; k < n_blocks; ++k) {
      vst1q_s8(dst + static_cast<size_t>(k) * 16,
               vcombine_s8(vld1_s8(q0 + k * 8), vld1_s8(q1 + k * 8)));
    }
  }
}

// Rounding before the next quantization can alter a whole transcription.
// Causal prefill therefore follows the two partial sums used by a single row.
template<bool Causal>
struct BlockSum {
  float32x4_t even = vdupq_n_f32(0.f), odd = vdupq_n_f32(0.f);
  void add(uint32_t group, int32x4_t dot, float32x4_t scale) {
    if (Causal && (group & 1))
      odd = vfmaq_f32(odd, vcvtq_f32_s32(dot), scale);
    else
      even = vfmaq_f32(even, vcvtq_f32_s32(dot), scale);
  }
  float32x4_t finish(float32x4_t scales) const {
    return vmulq_f32(Causal ? vaddq_f32(even, odd) : even, scales);
  }
};

template<bool Causal>
inline float32x4_t scale_int8_tile(int32x4_t dot, float32x4_t ws, float32x2_t xs) {
  const auto s = vcombine_f32(xs, xs);
  const auto value = vcvtq_f32_s32(dot);
  if constexpr (Causal) return vmulq_f32(value, vmulq_f32(ws, s));
  return vmulq_f32(vmulq_f32(value, ws), s);
}

#if defined(SONGYAN_QUANT_KERNELS_ONLY) && !defined(SONGYAN_KEYBOARD_ONLY)
#define SYLM_SPEECH_ARM64 1

template<bool Delta>
inline uint16x4_t q4_scale_bits(const QMatrix& mat, size_t offset) {
  auto bits = vld1_u16(mat.scales_f16 + offset);
  if constexpr (Delta) {
    int8x8_t d = vdup_n_s8(0);
    std::memcpy(&d, mat.scale_delta + offset, 4);
    bits = vadd_u16(bits, vreinterpret_u16_s16(vget_low_s16(vmovl_s8(d))));
  }
  return bits;
}

template<bool Delta>
inline float32x4_t q4_scales_shifted(const QMatrix& mat, size_t offset) {
  const auto bits = q4_scale_bits<Delta>(mat, offset);
  // Leave the signed nibbles in the upper half of each byte.
  return vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(bits)), 1.f/16);
}
#endif

// Unpack two rows once per window. All four 8-byte chunks stay in the
// same lane order as the interleaved activation pairs.
struct Q4RowPair {
  alignas(16) int8_t weights[2 * kMaxBatchedCols];
  float32x4_t scales[kMaxBatchedCols / 32];

  template<bool Wide = false>
  void unpack(const QMatrix& mat, uint32_t row) {
    const uint32_t groups = mat.cols / 32;
    const auto* a = mat.data + size_t(mat.cols / 2) * row;
    const auto* b = a + mat.cols / 2;
    const auto decode = [&](uint32_t g) {
      const auto pa = veorq_u8(vld1q_u8(a + g * 16), vdupq_n_u8(0x88));
      const auto pb = veorq_u8(vld1q_u8(b + g * 16), vdupq_n_u8(0x88));
      const auto lo = vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(pa), vreinterpretq_u64_u8(pb)));
      const auto hi = vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(pa), vreinterpretq_u64_u8(pb)));
      auto* dst = weights + g * 64;
      vst1q_s8(dst, vreinterpretq_s8_u8(vshlq_n_u8(lo, 4)));
      vst1q_s8(dst + 16, vreinterpretq_s8_u8(vshlq_n_u8(hi, 4)));
      vst1q_s8(dst + 32, vreinterpretq_s8_u8(vandq_u8(lo, vdupq_n_u8(0xf0))));
      vst1q_s8(dst + 48, vreinterpretq_s8_u8(vandq_u8(hi, vdupq_n_u8(0xf0))));
    };
#if defined(SYLM_SPEECH_ARM64)
    if constexpr (Wide) {
      for (uint32_t g = 0; g < groups; g += 4) {
        const auto read = [&](size_t pos) {
          return mat.has_scale_delta ? q4_scales_shifted<true>(mat, pos)
                                     : q4_scales_shifted<false>(mat, pos);
        };
        const size_t pos = size_t(groups)*row+g;
        const auto x = read(pos), y = read(pos+groups);
        const auto lo = vzip1q_f32(x, y), hi = vzip2q_f32(x, y);
        scales[g]   = vzip1q_f32(lo, lo);
        scales[g+1] = vzip2q_f32(lo, lo);
        scales[g+2] = vzip1q_f32(hi, hi);
        scales[g+3] = vzip2q_f32(hi, hi);
        for (unsigned i = 0; i < 4; ++i) decode(g+i);
      }
      return;
    }
#endif
    for (uint32_t g = 0; g < groups; ++g) {
      decode(g);
      const size_t pos = size_t(groups) * row + g;
      const float s0 = read_scale(mat, pos);
      const float s1 = read_scale(mat, pos + groups);
      scales[g] = vcombine_f32(vdup_n_f32(s0 / 16.f), vdup_n_f32(s1 / 16.f));
    }
  }
};

// A tile uses the same activation loads for up to four output rows, and
// the same weights for up to four frames. Keep the sums in registers.
template<bool Causal, unsigned Rows, unsigned Pairs>
SYLM_I8MM_ATTR inline void project_q4_tile(const Q4RowPair* packed, const int8_t* x,
                                           const float* xs, uint32_t cols, uint32_t stride,
                                           float* out) {
  BlockSum<Causal> sums[Rows][Pairs];
  for (uint32_t g = 0; g < cols / 32; ++g) {
    int32x4_t dots[Rows][Pairs] = {};
    for (uint32_t k = 0; k < 4; ++k) {
      int8x16_t activations[Pairs];
      for (unsigned p = 0; p < Pairs; ++p)
        activations[p] = vld1q_s8(x + (Pairs == 3 ? 16*((4*g+k)*Pairs+p)
                                                   : p * 2 * cols + 64 * g + 16 * k));
      for (unsigned r = 0; r < Rows; ++r) {
        const auto w = vld1q_s8(packed[r].weights + 64 * g + 16 * k);
        for (unsigned p = 0; p < Pairs; ++p)
          dots[r][p] = vmmlaq_s32(dots[r][p], w, activations[p]);
      }
    }
    for (unsigned r = 0; r < Rows; ++r)
      for (unsigned p = 0; p < Pairs; ++p)
        sums[r][p].add(g, dots[r][p], packed[r].scales[g]);
  }
  for (unsigned p = 0; p < Pairs; ++p) {
    const auto gain = vld1_f32(xs + 2 * p);
    for (unsigned r = 0; r < Rows; ++r) {
      const auto v = sums[r][p].finish(vcombine_f32(gain, gain));
      const auto z = vuzp_f32(vget_low_f32(v), vget_high_f32(v));
      auto* o = out + 2 * r + size_t(p) * 2 * stride;
      vst1_f32(o, z.val[0]);
      vst1_f32(o + stride, z.val[1]);
    }
  }
}

template<bool Causal, unsigned Rows>
SYLM_I8MM_ATTR inline void project_q4_rows(Q4RowPair* packed, const QMatrix& mat,
                                           uint32_t first, const int8_t* x, const float* xs,
                                           uint32_t batch, float* out) {
  for (unsigned r = 0; r < Rows; ++r) packed[r].unpack(mat, first + 2 * r);
  uint32_t j = 0;
  for (; j + 4 <= batch; j += 4)
    project_q4_tile<Causal, Rows, 2>(packed, x + size_t(j) * mat.cols, xs + j, mat.cols,
                                    mat.rows, out + size_t(j) * mat.rows + first);
  if (j + 2 <= batch)
    project_q4_tile<Causal, Rows, 1>(packed, x + size_t(j) * mat.cols, xs + j, mat.cols,
                                    mat.rows, out + size_t(j) * mat.rows + first);
}


#if defined(SYLM_SPEECH_ARM64)

#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
// Multiple frames use the same weight rows. Keep four output channels
// together, retaining the single-token order of both scale factors.
__attribute__((target("dotprod"))) inline void project_q8_prefill(
    const QMatrix& m, const int8_t* q, const float* xs, uint32_t n, uint32_t first,
    uint32_t last, float* out) {
  const auto* data = reinterpret_cast<const int8_t*>(m.data);
  for (uint32_t r = first; r < last; r += 4) {
    const auto ws = vld1q_f32(m.scales+r);
    for (uint32_t b = 0; b < n; b += 4) {
      int32x4_t sums[4][4]{};
      for (uint32_t j = 0; j < m.cols; j += 16) {
        int8x16_t w[4];
        for (uint32_t k = 0; k < 4; ++k) w[k] = vld1q_s8(data+size_t(r+k)*m.cols+j);
        for (uint32_t t = 0; t < 4; ++t) {
          const auto x = vld1q_s8(q+size_t(b+t)*m.cols+j);
          for (uint32_t k = 0; k < 4; ++k)
            sums[t][k] = vdotq_s32(sums[t][k], w[k], x);
        }
      }
      for (uint32_t t = 0; t < 4; ++t) {
        const auto* s = sums[t];
        const auto dots = vpaddq_s32(vpaddq_s32(s[0],s[1]), vpaddq_s32(s[2],s[3]));
        const auto y = vmulq_f32(vcvtq_f32_s32(dots), vmulq_n_f32(ws, xs[b+t]));
        vst1q_f32(out+size_t(b+t)*m.rows+r, y);
      }
    }
  }
}

// Non-I8MM CPUs use the single-vector reduction for each hypothesis.
// Apply it to a shared group before moving to the next four scales.
template<unsigned Batch>
__attribute__((target("dotprod"))) void project_q4_small_batch(
    const QMatrix& mat, const int8_t* q, const float* xs, uint32_t first, uint32_t last, float* out) {
  const uint32_t cols = mat.cols, groups = cols/32;
  for (uint32_t r = first; r < last; ++r) {
    float32x2_t sums[Batch]{};
    for (uint32_t g = 0; g < groups; g += 4) {
      const auto index = size_t(r)*groups + g;
      const auto bits = mat.has_scale_delta ? q4_scale_bits<true>(mat, index)
                                           : q4_scale_bits<false>(mat, index);
      for (uint32_t b = 0; b < Batch; ++b)
        sums[b] = accumulate_q4_groups(sums[b], mat.data + 16*index, q + b*cols + 32*g, bits);
    }
    for (uint32_t b = 0; b < Batch; ++b) out[b*mat.rows+r] = vaddv_f32(sums[b])*xs[b];
  }
}

// Keep one output channel per DOTPROD lane. Each weight quartet is
// transposed once for the whole window, without expanding the 4-bit codes.
struct Q4DotRows {
  alignas(16) int32_t codes[2*kMaxBatchedCols/4];
  alignas(16) float scales[4*(kMaxBatchedCols/32)];

  void pack(const QMatrix& mat, uint32_t row) {
    const uint32_t groups = mat.cols/32;
    const auto* data = mat.data + size_t(row)*groups*16;
    for (uint32_t g = 0; g < groups; ++g) {
      int32x4x4_t words;
      for (unsigned r = 0; r < 4; ++r) {
        const auto w = vld1q_u8(data+16*(g+r*groups));
        words.val[r] = vreinterpretq_s32_u8(veorq_u8(w, vdupq_n_u8(0x88)));
      }
      vst4q_s32(codes+16*g, words);
    }
    for (uint32_t g = 0; g < groups; g += 4) {
      float32x4x4_t block;
      for (unsigned r = 0; r < 4; ++r) {
        const auto offset = size_t(row+r)*groups+g;
        block.val[r] = mat.has_scale_delta ? q4_scales_shifted<true>(mat, offset)
                                           : q4_scales_shifted<false>(mat, offset);
      }
      vst4q_f32(scales+4*g, block);
    }
  }

  template<unsigned Frames, bool Causal>
  __attribute__((target("dotprod"))) void apply(const int8_t* q, const float* xs, uint32_t cols,
                                                uint32_t stride, float* out) const {
    float32x4_t sums[Frames]{};
    BlockSum<true> causal[Frames];
    for (uint32_t g = 0; g < cols/32; ++g) {
      int32x4_t dots[Frames]{};
      for (unsigned half = 0; half < 2; ++half) {
        int8x16_t w[4];
        for (unsigned k = 0; k < 4; ++k) {
          const auto v = vreinterpretq_u8_s32(vld1q_s32(codes+16*g+4*k));
          w[k] = vreinterpretq_s8_u8(half ? vandq_u8(v, vdupq_n_u8(0xf0)) : vshlq_n_u8(v, 4));
        }
        for (unsigned b = 0; b < Frames; ++b) {
          const auto a = vld1q_s8(q+b*cols+32*g+16*half);
          dots[b] = vdotq_laneq_s32(dots[b], w[0], a, 0);
          dots[b] = vdotq_laneq_s32(dots[b], w[1], a, 1);
          dots[b] = vdotq_laneq_s32(dots[b], w[2], a, 2);
          dots[b] = vdotq_laneq_s32(dots[b], w[3], a, 3);
        }
      }
      const auto ws = vld1q_f32(scales+4*g);
      for (unsigned b = 0; b < Frames; ++b) {
        if constexpr (Causal) causal[b].add(g, dots[b], ws);
        else sums[b] = vmlaq_f32(sums[b], vcvtq_f32_s32(dots[b]), ws);
      }
    }
    for (unsigned b = 0; b < Frames; ++b) {
      const auto y = Causal ? causal[b].finish(vdupq_n_f32(xs[b])) : vmulq_n_f32(sums[b], xs[b]);
      vst1q_f32(out+b*stride, y);
    }
  }
};

template<bool Causal = false>
__attribute__((target("dotprod"), noinline)) void project_q4_window(
    const QMatrix& mat, const int8_t* q, const float* xs, uint32_t frames, uint32_t first,
    uint32_t last, float* out) {
  Q4DotRows packed;
  const uint32_t cols = mat.cols, rows = mat.rows;
  for (uint32_t r = first; r < last; r += 4) {
    packed.pack(mat, r);
    uint32_t b = 0;
    for (; b+8 <= frames; b += 8)
      packed.apply<8,Causal>(q+b*cols, xs+b, cols, rows, out+size_t(b)*rows+r);
    if (b+4 <= frames) {
      packed.apply<4,Causal>(q+b*cols, xs+b, cols, rows, out+size_t(b)*rows+r);
      b += 4;
    }
    // The old four-frame kernel scores its tail with the single-row
    // reduction, which rounds differently from extending the last tile.
    for (; b < frames; ++b) {
      for (uint32_t h = r; h < r+4; ++h) {
        const auto* w = mat.data + size_t(h)*(cols/2);
        const auto off = size_t(h)*(cols/32);
#if defined(SYLM_RUNTIME_DOTPROD)
        out[size_t(b)*rows+h] = dot_q4_g32_row_dotprod(w, mat, off, q+b*cols, xs[b], cols);
#else
        out[size_t(b)*rows+h] = dot_q4_g32_row(w, mat, off, q+b*cols, xs[b], nullptr, cols);
#endif
      }
    }
  }
}
#endif

// Share the paired projection across two- and three-hypothesis searches.
// A third hypothesis reuses the same unpacked weights when present.
template<bool Delta, bool Third>
SYLM_I8MM_ATTR void project_q4_beam(const QMatrix& mat, const int8_t* q, const int8_t* packed,
                                     const float* xs, uint32_t first, uint32_t last, float* out) {
  const uint32_t cols = mat.cols, groups = cols/32;
  const auto gains = vcombine_f32(vld1_f32(xs), vld1_f32(xs));
  for (uint32_t r = first; r < last; r += 2) {
    const auto* w0 = mat.data + size_t(r)*cols/2;
    const auto* w1 = w0 + cols/2;
    BlockSum<false> pair;
    // Match dot_q4_g32_row's compile-time accumulation order exactly.
#if defined(__ARM_FEATURE_DOTPROD)
    BlockSum<true> third;
#else
    float32x4_t third = {};
#endif
    for (uint32_t base = 0; base < groups; base += 4) {
      const auto a = q4_scales_shifted<Delta>(mat, size_t(r)*groups + base);
      const auto b = q4_scales_shifted<Delta>(mat, size_t(r+1)*groups + base);
      const auto lo = vzip1q_f32(a, b), hi = vzip2q_f32(a, b);
      const float32x4_t scales[] = {vzip1q_f32(lo, lo), vzip2q_f32(lo, lo),
                                    vzip1q_f32(hi, hi), vzip2q_f32(hi, hi)};
      for (unsigned i = 0; i < 4; ++i) {
        const uint32_t g = base+i;
        const auto p = veorq_u8(vld1q_u8(w0 + g*16), vdupq_n_u8(0x88));
        const auto t = veorq_u8(vld1q_u8(w1 + g*16), vdupq_n_u8(0x88));
        const auto l = vcombine_u8(vget_low_u8(p), vget_low_u8(t));
        const auto h = vcombine_u8(vget_high_u8(p), vget_high_u8(t));
        const int8x16_t rows[] = {
            vreinterpretq_s8_u8(vshlq_n_u8(l, 4)), vreinterpretq_s8_u8(vshlq_n_u8(h, 4)),
            vreinterpretq_s8_u8(vandq_u8(l, vdupq_n_u8(0xf0))),
            vreinterpretq_s8_u8(vandq_u8(h, vdupq_n_u8(0xf0)))};
        int32x4_t dot = {};
        for (unsigned j = 0; j < 4; ++j)
          dot = vmmlaq_s32(dot, rows[j], vld1q_s8(packed + 64*g + 16*j));
        pair.add(i, dot, scales[i]);
        if constexpr (Third) {
          int32x4_t tail = {};
          for (unsigned j = 0; j < 4; ++j) {
            const auto x = vld1_s8(q + 2*cols + 32*g + 8*j);
#if defined(__ARM_FEATURE_DOTPROD)
            tail = vdotq_s32(tail, rows[j], vcombine_s8(x, x));
#else
            tail = vmmlaq_s32(tail, rows[j], vcombine_s8(x, x));
#endif
          }
#if defined(__ARM_FEATURE_DOTPROD)
          tail = vpaddq_s32(tail, tail);
          third.add(i, vzip1q_s32(tail, tail), scales[i]);
#else
          // Like the scalar tail, honor the compiler's FP contraction mode.
          third += vcvtq_f32_s32(tail) * scales[i];
#endif
        }
      }
    }
    const auto two = pair.finish(gains);
    const auto split = vuzp_f32(vget_low_f32(two), vget_high_f32(two));
    vst1_f32(out + r, split.val[0]);
    vst1_f32(out + mat.rows + r, split.val[1]);
    if constexpr (Third) {
#if defined(__ARM_FEATURE_DOTPROD)
      const auto one = third.finish(vdupq_n_f32(xs[2]));
#else
      const auto one = vmulq_n_f32(third, xs[2]);
#endif
      vst1_f32(out + 2*mat.rows + r, vget_low_f32(vuzp1q_f32(one, one)));
    }
  }
}
#endif

// ARMv8.6-A I8MM (SMMLA) batched Q4_G32 GEMM over row slice [r_begin, r_end).
// Each vmmlaq_s32 executes 32 INT8 MACs with zero horizontal reduction overhead.
template<bool Causal>
SYLM_I8MM_ATTR void matmul_q4_i8mm_range(const QMatrix& mat, const float* x_all,
                                         const int8_t* qx_all, const int8_t* xpack,
                                         const float* xs_all, uint32_t N, uint32_t r_begin,
                                         uint32_t r_end, float* out_all) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
  const uint32_t n_groups = C / 32;
  const size_t row_bytes = C / 2;
  const uint32_t n_pairs = N / 2;
  const uint8x16_t mask0f = vdupq_n_u8(0x0F);
  const int8x16_t bias8 = vdupq_n_s8(8);

  if (n_pairs == 2) {
    // Fast register-resident path for N=4/5 (Tier-3 beam=4, predict_next, incremental hits):
    // unpacks Q4 nibbles directly into SMMLA tiles without stack bounce.
    const int8_t* xp0_base = xpack;
    const int8_t* xp1_base = xpack + static_cast<size_t>(2) * C;
    const float32x2_t xs01_h = vld1_f32(xs_all);
    const float32x2_t xs23_h = vld1_f32(xs_all + 2);
    const float32x4_t xs01 = vcombine_f32(xs01_h, xs01_h);
    const float32x4_t xs23 = vcombine_f32(xs23_h, xs23_h);
    uint32_t r = r_begin;
    for (; r + 1 < r_end; r += 2) {
      if (r + 3 < r_end) {
        __builtin_prefetch(mat.data + static_cast<size_t>(r + 2) * row_bytes, 0, 1);
        __builtin_prefetch(mat.data + static_cast<size_t>(r + 3) * row_bytes, 0, 1);
      }
      const uint8_t* w0 = mat.data + static_cast<size_t>(r) * row_bytes;
      const uint8_t* w1 = w0 + row_bytes;
      const size_t base = size_t(r) * n_groups;

      BlockSum<Causal> sum01;
      BlockSum<Causal> sum23;
      for (uint32_t g = 0; g < n_groups; ++g) {
        uint8x16_t p0 = vld1q_u8(w0 + g * 16);
        uint8x16_t p1 = vld1q_u8(w1 + g * 16);
        int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
        int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
        int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
        int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

        int8x16_t W0 = vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo));
        int8x16_t W1 = vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo));
        int8x16_t W2 = vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi));
        int8x16_t W3 = vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi));

        const int8_t* xp0 = xp0_base + static_cast<size_t>(g) * 64;
        const int8_t* xp1 = xp1_base + static_cast<size_t>(g) * 64;

        int32x4_t a01 = vdupq_n_s32(0);
        int32x4_t a23 = vdupq_n_s32(0);
        a01 = vmmlaq_s32(a01, W0, vld1q_s8(xp0));
        a23 = vmmlaq_s32(a23, W0, vld1q_s8(xp1));
        a01 = vmmlaq_s32(a01, W1, vld1q_s8(xp0 + 16));
        a23 = vmmlaq_s32(a23, W1, vld1q_s8(xp1 + 16));
        a01 = vmmlaq_s32(a01, W2, vld1q_s8(xp0 + 32));
        a23 = vmmlaq_s32(a23, W2, vld1q_s8(xp1 + 32));
        a01 = vmmlaq_s32(a01, W3, vld1q_s8(xp0 + 48));
        a23 = vmmlaq_s32(a23, W3, vld1q_s8(xp1 + 48));

        float s0 = read_scale(mat, base + g);
        float s1 = read_scale(mat, base + n_groups + g);
        float32x4_t ws = vcombine_f32(vdup_n_f32(s0), vdup_n_f32(s1));
        sum01.add(g, a01, ws);
        sum23.add(g, a23, ws);
      }
      float32x4_t f01 = sum01.finish(xs01);
      float32x4_t f23 = sum23.finish(xs23);
      out_all[static_cast<size_t>(0) * R + r] = vgetq_lane_f32(f01, 0);
      out_all[static_cast<size_t>(1) * R + r] = vgetq_lane_f32(f01, 1);
      out_all[static_cast<size_t>(0) * R + r + 1] = vgetq_lane_f32(f01, 2);
      out_all[static_cast<size_t>(1) * R + r + 1] = vgetq_lane_f32(f01, 3);
      out_all[static_cast<size_t>(2) * R + r] = vgetq_lane_f32(f23, 0);
      out_all[static_cast<size_t>(3) * R + r] = vgetq_lane_f32(f23, 1);
      out_all[static_cast<size_t>(2) * R + r + 1] = vgetq_lane_f32(f23, 2);
      out_all[static_cast<size_t>(3) * R + r + 1] = vgetq_lane_f32(f23, 3);
    }
    if (r < r_end) {
      const uint8_t* w0 = mat.data + static_cast<size_t>(r) * row_bytes;
      const size_t base = size_t(r) * n_groups;
      for (uint32_t b = 0; b < 4; ++b) {
        out_all[static_cast<size_t>(b) * R + r] =
            dot_q4_g32_row(w0, mat, base, qx_all + static_cast<size_t>(b) * C, xs_all[b],
                           x_all + static_cast<size_t>(b) * C, C);
      }
    }
  } else if (n_pairs == 1) {
    // Register-resident path for N=2/3 (common during incremental typing KV-cache hits).
    const float32x2_t xs01_h = vld1_f32(xs_all);
    const float32x4_t xs01 = vcombine_f32(xs01_h, xs01_h);
    uint32_t r = r_begin;
    for (; r + 1 < r_end; r += 2) {
      if (r + 3 < r_end) {
        __builtin_prefetch(mat.data + static_cast<size_t>(r + 2) * row_bytes, 0, 1);
        __builtin_prefetch(mat.data + static_cast<size_t>(r + 3) * row_bytes, 0, 1);
      }
      const uint8_t* w0 = mat.data + static_cast<size_t>(r) * row_bytes;
      const uint8_t* w1 = w0 + row_bytes;
      const size_t base = size_t(r) * n_groups;

      BlockSum<Causal> sum01;
      for (uint32_t g = 0; g < n_groups; ++g) {
        uint8x16_t p0 = vld1q_u8(w0 + g * 16);
        uint8x16_t p1 = vld1q_u8(w1 + g * 16);
        int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p0, mask0f)), bias8);
        int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p0, 4)), bias8);
        int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p1, mask0f)), bias8);
        int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p1, 4)), bias8);

        const int8_t* xp0 = xpack + static_cast<size_t>(g) * 64;
        int32x4_t a01 = vdupq_n_s32(0);
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_low_s8(w0_lo), vget_low_s8(w1_lo)), vld1q_s8(xp0));
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo)), vld1q_s8(xp0 + 16));
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi)), vld1q_s8(xp0 + 32));
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi)), vld1q_s8(xp0 + 48));

        float s0 = read_scale(mat, base + g);
        float s1 = read_scale(mat, base + n_groups + g);
        sum01.add(g, a01, vcombine_f32(vdup_n_f32(s0), vdup_n_f32(s1)));
      }
      float32x4_t f01 = sum01.finish(xs01);
      out_all[static_cast<size_t>(0) * R + r] = vgetq_lane_f32(f01, 0);
      out_all[static_cast<size_t>(1) * R + r] = vgetq_lane_f32(f01, 1);
      out_all[static_cast<size_t>(0) * R + r + 1] = vgetq_lane_f32(f01, 2);
      out_all[static_cast<size_t>(1) * R + r + 1] = vgetq_lane_f32(f01, 3);
    }
    if (r < r_end) {
      const uint8_t* w0 = mat.data + static_cast<size_t>(r) * row_bytes;
      const size_t base = size_t(r) * n_groups;
      for (uint32_t b = 0; b < 2; ++b) {
        out_all[static_cast<size_t>(b) * R + r] =
            dot_q4_g32_row(w0, mat, base, qx_all + static_cast<size_t>(b) * C, xs_all[b],
                           x_all + static_cast<size_t>(b) * C, C);
      }
    }
  } else {
    Q4RowPair packed[2];
    uint32_t r = r_begin;
    for (; r + 3 < r_end; r += 4)
      project_q4_rows<Causal, 2>(packed, mat, r, xpack, xs_all, N, out_all);
    if (r + 1 < r_end) {
      project_q4_rows<Causal, 1>(packed, mat, r, xpack, xs_all, N, out_all);
      r += 2;
    }
    if (r < r_end) {
      const uint8_t* w0 = mat.data + static_cast<size_t>(r) * row_bytes;
      const size_t base = size_t(r) * n_groups;
      for (uint32_t b = 0; b < 2 * n_pairs; ++b) {
        out_all[static_cast<size_t>(b) * R + r] =
            dot_q4_g32_row(w0, mat, base, qx_all + static_cast<size_t>(b) * C, xs_all[b],
                           x_all + static_cast<size_t>(b) * C, C);
      }
    }
  }

  // Handle single trailing odd activation vector when N is odd
  if ((N & 1u) != 0) {
    const uint32_t b = N - 1;
    const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
    const float* xb = x_all + static_cast<size_t>(b) * C;
    for (uint32_t r = r_begin; r < r_end; ++r) {
      const uint8_t* w_row = mat.data + static_cast<size_t>(r) * row_bytes;
      const size_t base = size_t(r) * n_groups;
      out_all[static_cast<size_t>(b) * R + r] =
          dot_q4_g32_row(w_row, mat, base, qb, xs_all[b], xb, C);
    }
  }
}

template<bool Causal = false>
inline void matmul_q4_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                           const int8_t* xpack, const float* xs_all, uint32_t N, float* out_all) {
  const uint32_t R = mat.rows;
  const uint64_t work = static_cast<uint64_t>(N) * R * mat.cols;
  if (work >= 1200000ULL && R >= 128) {
    // Partition in row pairs so every thread keeps 2-row SMMLA alignment without odd-row splits.
    const uint32_t row_pairs = (R + 1) / 2;
    SylmThreadPool::instance().parallel_for_chunks(
        row_pairs, 32, [&](uint32_t p0, uint32_t p1) {
          uint32_t r0 = p0 * 2;
          uint32_t r1 = std::min(R, p1 * 2);
          matmul_q4_i8mm_range<Causal>(mat, x_all, qx_all, xpack, xs_all, N, r0, r1, out_all);
        });
  } else {
    matmul_q4_i8mm_range<Causal>(mat, x_all, qx_all, xpack, xs_all, N, 0, R, out_all);
  }
}

template<bool Causal>
SYLM_I8MM_ATTR void matmul_q8_i8mm_range(const QMatrix& mat, const float* x_all,
                                         const int8_t* qx_all, const int8_t* xpack,
                                         const float* xs_all, uint32_t N, uint32_t r_begin,
                                         uint32_t r_end, float* out_all) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
  const uint32_t n_blocks = C / 8;
  const uint32_t n_pairs = N / 2;
  const int8_t* idata = reinterpret_cast<const int8_t*>(mat.data);
  // Retain eight output rows and eight frames in registers. Each activation
  // vector is shared by four row pairs, preserving the original integer dots
  // and the two rounding orders used for acoustic and causal projections.
  const uint32_t wide_end = r_begin + (r_end-r_begin)/8*8;
  const uint32_t wide_pairs = n_pairs/4*4;
  for (uint32_t first = r_begin; first < wide_end && wide_pairs; first += 8) {
    const int8_t* base = idata + static_cast<size_t>(first)*C;
    for (uint32_t pair = 0; pair < wide_pairs; pair += 4) {
      const int8_t* input = xpack + static_cast<size_t>(pair)*2*C;
      int32x4_t sums[4][4] = {};
      for (uint32_t k = 0; k < n_blocks; ++k) {
        const auto* sample = input + k*16;
        int8x16_t a = vld1q_s8(sample);
        int8x16_t b = vld1q_s8(sample+2*C);
        int8x16_t c = vld1q_s8(sample+4*C);
        int8x16_t d = vld1q_s8(sample+6*C);
        for (uint32_t i = 0; i < 4; ++i) {
          const auto* row = base + 2*i*C + k*8;
          int8x16_t w = vcombine_s8(vld1_s8(row), vld1_s8(row+C));
          sums[i][0] = vmmlaq_s32(sums[i][0], w, a);
          sums[i][1] = vmmlaq_s32(sums[i][1], w, b);
          sums[i][2] = vmmlaq_s32(sums[i][2], w, c);
          sums[i][3] = vmmlaq_s32(sums[i][3], w, d);
        }
      }
      for (uint32_t i = 0; i < 4; i += 2) {
        const auto ws = vld1q_f32(mat.scales+first+2*i);
        const auto w01 = vzip1q_f32(ws, ws), w23 = vzip2q_f32(ws, ws);
        for (uint32_t j = 0; j < 4; ++j) {
          uint32_t frame = 2*(pair+j);
          auto xs = vld1_f32(xs_all+frame);
          auto v01 = scale_int8_tile<Causal>(sums[i][j], w01, xs);
          auto v23 = scale_int8_tile<Causal>(sums[i+1][j], w23, xs);
          float* dest = out_all + static_cast<size_t>(frame)*R+first+2*i;
          vst1q_f32(dest, vuzp1q_f32(v01, v23));
          vst1q_f32(dest+R, vuzp2q_f32(v01, v23));
        }
      }
    }
  }
  uint32_t r = r_begin;
  for (; r + 1 < r_end; r += 2) {
    const int8_t* w0 = idata + static_cast<size_t>(r) * C;
    const int8_t* w1 = w0 + C;
    float32x4_t ws = vcombine_f32(vdup_n_f32(mat.scales[r]), vdup_n_f32(mat.scales[r + 1]));
    uint32_t p = r < wide_end ? wide_pairs : 0;
    for (; p + 1 < n_pairs; p += 2) {
      const int8_t* xp0 = xpack + static_cast<size_t>(p) * 2 * C;
      const int8_t* xp1 = xp0 + static_cast<size_t>(2) * C;
      int32x4_t a01 = vdupq_n_s32(0);
      int32x4_t a23 = vdupq_n_s32(0);
      for (uint32_t k = 0; k < n_blocks; ++k) {
        int8x16_t W = vcombine_s8(vld1_s8(w0 + k * 8), vld1_s8(w1 + k * 8));
        a01 = vmmlaq_s32(a01, W, vld1q_s8(xp0 + static_cast<size_t>(k) * 16));
        a23 = vmmlaq_s32(a23, W, vld1q_s8(xp1 + static_cast<size_t>(k) * 16));
      }
      const uint32_t b0 = 2 * p;
      float32x2_t xs01_h = vld1_f32(xs_all + b0);
      float32x2_t xs23_h = vld1_f32(xs_all + b0 + 2);
      float32x4_t f01 = scale_int8_tile<Causal>(a01, ws, xs01_h);
      float32x4_t f23 = scale_int8_tile<Causal>(a23, ws, xs23_h);
      out_all[static_cast<size_t>(b0) * R + r] = vgetq_lane_f32(f01, 0);
      out_all[static_cast<size_t>(b0 + 1) * R + r] = vgetq_lane_f32(f01, 1);
      out_all[static_cast<size_t>(b0) * R + r + 1] = vgetq_lane_f32(f01, 2);
      out_all[static_cast<size_t>(b0 + 1) * R + r + 1] = vgetq_lane_f32(f01, 3);
      out_all[static_cast<size_t>(b0 + 2) * R + r] = vgetq_lane_f32(f23, 0);
      out_all[static_cast<size_t>(b0 + 3) * R + r] = vgetq_lane_f32(f23, 1);
      out_all[static_cast<size_t>(b0 + 2) * R + r + 1] = vgetq_lane_f32(f23, 2);
      out_all[static_cast<size_t>(b0 + 3) * R + r + 1] = vgetq_lane_f32(f23, 3);
    }
    for (; p < n_pairs; ++p) {
      const int8_t* xp0 = xpack + static_cast<size_t>(p) * 2 * C;
      int32x4_t a01 = vdupq_n_s32(0);
      for (uint32_t k = 0; k < n_blocks; ++k) {
        int8x16_t W = vcombine_s8(vld1_s8(w0 + k * 8), vld1_s8(w1 + k * 8));
        a01 = vmmlaq_s32(a01, W, vld1q_s8(xp0 + static_cast<size_t>(k) * 16));
      }
      const uint32_t b0 = 2 * p;
      float32x2_t xs01_h = vld1_f32(xs_all + b0);
      float32x4_t f01 = scale_int8_tile<Causal>(a01, ws, xs01_h);
      out_all[static_cast<size_t>(b0) * R + r] = vgetq_lane_f32(f01, 0);
      out_all[static_cast<size_t>(b0 + 1) * R + r] = vgetq_lane_f32(f01, 1);
      out_all[static_cast<size_t>(b0) * R + r + 1] = vgetq_lane_f32(f01, 2);
      out_all[static_cast<size_t>(b0 + 1) * R + r + 1] = vgetq_lane_f32(f01, 3);
    }
  }
  if (r < r_end) {
    const int8_t* w0 = idata + static_cast<size_t>(r) * C;
    for (uint32_t b = 0; b < 2 * n_pairs; ++b) {
      out_all[static_cast<size_t>(b) * R + r] =
          dot_q8_row(w0, mat.scales[r], qx_all + static_cast<size_t>(b) * C, xs_all[b],
                     x_all + static_cast<size_t>(b) * C, C);
    }
  }
  if ((N & 1u) != 0) {
    const uint32_t b = N - 1;
    const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
    const float* xb = x_all + static_cast<size_t>(b) * C;
    for (uint32_t rr = r_begin; rr < r_end; ++rr) {
      out_all[static_cast<size_t>(b) * R + rr] =
          dot_q8_row(idata + static_cast<size_t>(rr) * C, mat.scales[rr], qb, xs_all[b], xb, C);
    }
  }
}

template<bool Causal = false>
inline void matmul_q8_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                           const int8_t* xpack, const float* xs_all, uint32_t N, float* out_all) {
  const uint32_t R = mat.rows;
  const uint64_t work = static_cast<uint64_t>(N) * R * mat.cols;
  if (work >= 1200000ULL && R >= 128) {
    const uint32_t row_pairs = (R + 1) / 2;
    const uint32_t max_t = (work >= 2400000ULL) ? 4u : 2u;
    SylmThreadPool::instance().parallel_for_chunks(
        row_pairs, 48, max_t, [&](uint32_t p0, uint32_t p1) {
          uint32_t r0 = p0 * 2;
          uint32_t r1 = std::min(R, p1 * 2);
          matmul_q8_i8mm_range<Causal>(mat, x_all, qx_all, xpack, xs_all, N, r0, r1, out_all);
        });
  } else {
    matmul_q8_i8mm_range<Causal>(mat, x_all, qx_all, xpack, xs_all, N, 0, R, out_all);
  }
}
#endif

// Batched GEMM over N pre-quantized input rows: uses ARMv8.6-A I8MM SMMLA (2x4 tiles) when
// available, otherwise unpacks each Q4 weight row ONCE into L1 and runs 4-wide NEON dotprod.
inline void quantize_batch(const float* x_all, uint32_t N, uint32_t cols, int8_t* qx_all,
                           float* xs_all, int8_t* xpack_i8mm = nullptr) {
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
  for (uint32_t b = 0; b < N; ++b) {
    xs_all[b] = quantize_act(x_all + static_cast<size_t>(b) * cols,
                             qx_all + static_cast<size_t>(b) * cols, cols);
  }
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
  if (xpack_i8mm && N >= 2 && (cols % 8) == 0 && cpu_has_i8mm()) {
    pack_activations_i8mm(qx_all, N, cols, xpack_i8mm);
  }
#else
  (void)xpack_i8mm;
#endif
#else
  (void)x_all;
  (void)qx_all;
  (void)xpack_i8mm;
  for (uint32_t b = 0; b < N; ++b) xs_all[b] = 1.0f;
#endif
}

inline void matmul_q_batch_prequant(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                                    const float* xs_all, uint32_t N, float* out_all,
                                    const int8_t* xpack_i8mm = nullptr) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
  if (xpack_i8mm && N >= 2 && C <= kMaxBatchedCols && (C % 8) == 0 && cpu_has_i8mm()) {
    if (mat.is_int4) {
      matmul_q4_i8mm(mat, x_all, qx_all, xpack_i8mm, xs_all, N, out_all);
    } else {
      matmul_q8_i8mm(mat, x_all, qx_all, xpack_i8mm, xs_all, N, out_all);
    }
    return;
  }
#else
  (void)xpack_i8mm;
#endif
#if defined(SYLM_RUNTIME_DOTPROD)
  const bool use_dp = cpu_has_dotprod();
#endif
  auto run_fallback_range = [&](uint32_t r_begin, uint32_t r_end) {
    if (mat.is_int4) {
      const uint32_t n_groups = C / 32;
      const size_t row_bytes = C / 2;
#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
#if defined(SYLM_SPEECH_ARM64)
      bool small = (N == 2 || N == 3) && mat.scales_f16 && C % 128 == 0;
#if defined(SYLM_RUNTIME_DOTPROD)
      small = small && use_dp;
#endif
      if (small) {
        const auto project = N == 2 ? project_q4_small_batch<2> : project_q4_small_batch<3>;
        project(mat, qx_all, xs_all, r_begin, r_end, out_all);
        return;
      }
#endif
      bool can_fast_dp = (N >= 4 && C <= kMaxBatchedCols);
#if defined(SYLM_RUNTIME_DOTPROD)
      can_fast_dp = can_fast_dp && use_dp;
#endif
#if defined(SYLM_SPEECH_ARM64)
      if (can_fast_dp && mat.scales_f16 && !(C%128)) {
        // A three-way split of 1280 output rows leaves a partial quartet
        // on every worker. Only those trailing rows need the one-row path.
        const auto end = r_end - (r_end-r_begin)%4;
        project_q4_window(mat, qx_all, xs_all, N, r_begin, end, out_all);
        if (end == r_end) return;
        r_begin = end;
      }
#endif
      if (can_fast_dp) {
        alignas(16) int8_t w_u[kMaxBatchedCols];
        float ws_u[kMaxBatchedCols / 32];
        const uint8x16_t mask0f = vdupq_n_u8(0x0F);
        const int8x16_t bias8 = vdupq_n_s8(8);
        for (uint32_t r = r_begin; r < r_end; ++r) {
          const uint8_t* w_row = mat.data + static_cast<size_t>(r) * row_bytes;
          const size_t base = size_t(r) * n_groups;
          for (uint32_t g = 0; g < n_groups; ++g) {
            uint8x16_t p = vld1q_u8(w_row + g * 16);
            vst1q_s8(w_u + g * 32, vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p, mask0f)), bias8));
            vst1q_s8(w_u + g * 32 + 16, vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p, 4)), bias8));
            ws_u[g] = read_scale(mat, base + g);
          }
          uint32_t b = 0;
          for (; b + 3 < N; b += 4) {
            const int8_t* q0 = qx_all + static_cast<size_t>(b) * C;
            const int8_t* q1 = q0 + C;
            const int8_t* q2 = q1 + C;
            const int8_t* q3 = q2 + C;
#if defined(SYLM_RUNTIME_DOTPROD)
            dot_q4_u8_4x_dotprod(w_u, ws_u, n_groups, q0, q1, q2, q3, xs_all + b,
                                 &out_all[static_cast<size_t>(b) * R + r],
                                 &out_all[static_cast<size_t>(b + 1) * R + r],
                                 &out_all[static_cast<size_t>(b + 2) * R + r],
                                 &out_all[static_cast<size_t>(b + 3) * R + r]);
#else
            const int32x4_t zero = vdupq_n_s32(0);
            float32x4_t facc = vdupq_n_f32(0.0f);
            for (uint32_t g = 0; g < n_groups; ++g) {
              const uint32_t off = g * 32;
              int8x16_t w_lo = vld1q_s8(w_u + off);
              int8x16_t w_hi = vld1q_s8(w_u + off + 16);
              int32x4_t a0 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q0 + off)), w_hi,
                                       vld1q_s8(q0 + off + 16));
              int32x4_t a1 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q1 + off)), w_hi,
                                       vld1q_s8(q1 + off + 16));
              int32x4_t a2 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q2 + off)), w_hi,
                                       vld1q_s8(q2 + off + 16));
              int32x4_t a3 = vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q3 + off)), w_hi,
                                       vld1q_s8(q3 + off + 16));
              int32x4_t s4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
              facc = vmlaq_n_f32(facc, vcvtq_f32_s32(s4), ws_u[g]);
            }
            facc = vmulq_f32(facc, vld1q_f32(xs_all + b));
            out_all[static_cast<size_t>(b) * R + r] = vgetq_lane_f32(facc, 0);
            out_all[static_cast<size_t>(b + 1) * R + r] = vgetq_lane_f32(facc, 1);
            out_all[static_cast<size_t>(b + 2) * R + r] = vgetq_lane_f32(facc, 2);
            out_all[static_cast<size_t>(b + 3) * R + r] = vgetq_lane_f32(facc, 3);
#endif
          }
          for (; b < N; ++b) {
            const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
#if defined(SYLM_RUNTIME_DOTPROD)
            out_all[static_cast<size_t>(b) * R + r] =
                dot_q4_g32_row_dotprod(w_row, mat, base, qb, xs_all[b], C);
#else
            out_all[static_cast<size_t>(b) * R + r] = dot_q4_g32_row(
                w_row, mat, base, qb, xs_all[b], x_all + static_cast<size_t>(b) * C, C);
#endif
          }
        }
        return;
      }
#endif
      // Generic row-outer fallback (keeps each weight row hot in L1 across all N vectors).
      for (uint32_t r = r_begin; r < r_end; ++r) {
        const uint8_t* w_row = mat.data + static_cast<size_t>(r) * row_bytes;
        const size_t base = size_t(r) * n_groups;
        for (uint32_t b = 0; b < N; ++b) {
          const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
#if defined(SYLM_RUNTIME_DOTPROD)
          if (use_dp) {
            out_all[static_cast<size_t>(b) * R + r] =
                dot_q4_g32_row_dotprod(w_row, mat, base, qb, xs_all[b], C);
            continue;
          }
#endif
          out_all[static_cast<size_t>(b) * R + r] =
              dot_q4_g32_row(w_row, mat, base, qb, xs_all[b], x_all + static_cast<size_t>(b) * C, C);
        }
      }
    } else {
      const int8_t* idata = reinterpret_cast<const int8_t*>(mat.data);
#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
      bool can_fast_dp = (N >= 4);
#if defined(SYLM_RUNTIME_DOTPROD)
      can_fast_dp = can_fast_dp && use_dp;
#endif
      if (can_fast_dp) {
        for (uint32_t r = r_begin; r < r_end; ++r) {
          const int8_t* w_row = idata + static_cast<size_t>(r) * C;
          const float w_scale = mat.scales[r];
          uint32_t b = 0;
          for (; b + 3 < N; b += 4) {
            const int8_t* q0 = qx_all + static_cast<size_t>(b) * C;
            const int8_t* q1 = q0 + C;
            const int8_t* q2 = q1 + C;
            const int8_t* q3 = q2 + C;
#if defined(SYLM_RUNTIME_DOTPROD)
            dot_q8_4x_dotprod(w_row, w_scale, C, q0, q1, q2, q3, xs_all + b,
                              &out_all[static_cast<size_t>(b) * R + r],
                              &out_all[static_cast<size_t>(b + 1) * R + r],
                              &out_all[static_cast<size_t>(b + 2) * R + r],
                              &out_all[static_cast<size_t>(b + 3) * R + r]);
#else
            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0);
            int32x4_t a3 = vdupq_n_s32(0);
            uint32_t i = 0;
            for (; i + 16 <= C; i += 16) {
              int8x16_t vw = vld1q_s8(w_row + i);
              a0 = vdotq_s32(a0, vw, vld1q_s8(q0 + i));
              a1 = vdotq_s32(a1, vw, vld1q_s8(q1 + i));
              a2 = vdotq_s32(a2, vw, vld1q_s8(q2 + i));
              a3 = vdotq_s32(a3, vw, vld1q_s8(q3 + i));
            }
            int32x4_t s4 = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
            float32x4_t fout =
                vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(s4), w_scale), vld1q_f32(xs_all + b));
            float o0 = vgetq_lane_f32(fout, 0);
            float o1 = vgetq_lane_f32(fout, 1);
            float o2 = vgetq_lane_f32(fout, 2);
            float o3 = vgetq_lane_f32(fout, 3);
            for (; i < C; ++i) {
              float wf = static_cast<float>(w_row[i]) * w_scale;
              o0 += wf * static_cast<float>(q0[i]) * xs_all[b];
              o1 += wf * static_cast<float>(q1[i]) * xs_all[b + 1];
              o2 += wf * static_cast<float>(q2[i]) * xs_all[b + 2];
              o3 += wf * static_cast<float>(q3[i]) * xs_all[b + 3];
            }
            out_all[static_cast<size_t>(b) * R + r] = o0;
            out_all[static_cast<size_t>(b + 1) * R + r] = o1;
            out_all[static_cast<size_t>(b + 2) * R + r] = o2;
            out_all[static_cast<size_t>(b + 3) * R + r] = o3;
#endif
          }
          for (; b < N; ++b) {
            const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
#if defined(SYLM_RUNTIME_DOTPROD)
            out_all[static_cast<size_t>(b) * R + r] =
                dot_q8_row_dotprod(w_row, w_scale, qb, xs_all[b], C);
#else
            out_all[static_cast<size_t>(b) * R + r] =
                dot_q8_row(w_row, w_scale, qb, xs_all[b], x_all + static_cast<size_t>(b) * C, C);
#endif
          }
        }
        return;
      }
#endif
      for (uint32_t r = r_begin; r < r_end; ++r) {
        const int8_t* w_row = idata + static_cast<size_t>(r) * C;
        const float w_scale = mat.scales[r];
        for (uint32_t b = 0; b < N; ++b) {
          const int8_t* qb = qx_all + static_cast<size_t>(b) * C;
#if defined(SYLM_RUNTIME_DOTPROD)
          if (use_dp) {
            out_all[static_cast<size_t>(b) * R + r] =
                dot_q8_row_dotprod(w_row, w_scale, qb, xs_all[b], C);
            continue;
          }
#endif
          out_all[static_cast<size_t>(b) * R + r] =
              dot_q8_row(w_row, w_scale, qb, xs_all[b], x_all + static_cast<size_t>(b) * C, C);
        }
      }
    }
  };
  const uint64_t work = static_cast<uint64_t>(N) * R * C;
  if (work >= 1000000ULL && R >= 128) {
    const uint32_t max_t = (work >= 2000000ULL) ? 4u : 2u;
    SylmThreadPool::instance().parallel_for_chunks(R, 48, max_t, run_fallback_range);
  } else {
    run_fallback_range(0, R);
  }
}

#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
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

#endif
}  // namespace

template<uint32_t Dim>
songyan::QuantQuery<Dim>::QuantQuery(const float* src) : values(src) {
  for (uint32_t g = 0; g < Dim/32; ++g)
    scale[g] = quantize_act(src+32*g, q+32*g, 32);
}

template<uint32_t Dim>
void songyan::Q8G32<Dim>::store(const float* src) {
  for (uint32_t g = 0; g < Dim/32; ++g)
    scale[g] = fp32_to_fp16(quantize_act(src+32*g, q+32*g, 32));
}

template<uint32_t Dim>
float songyan::Q8G32<Dim>::dot(const QuantQuery<Dim>& query) const {
  float sum = 0.f;
  for (uint32_t g = 0; g < Dim/32; ++g) {
    const uint32_t i = 32*g;
    sum += dot_q8_row(q+i, fp16_to_fp32(scale[g]), query.q+i, query.scale[g], query.values+i, 32);
  }
  return sum;
}

template<uint32_t Dim>
void songyan::Q8G32<Dim>::accumulate(float* out, float weight) const {
  for (uint32_t g = 0; g < Dim/32; ++g) {
    const float w = weight*fp16_to_fp32(scale[g]);
    for (uint32_t i = 32*g; i < 32*g+32; ++i) out[i] += q[i]*w;
  }
}

template struct songyan::QuantQuery<64>;
template struct songyan::QuantQuery<128>;
template struct songyan::Q8G32<64>;
template struct songyan::Q8G32<128>;

void songyan::SpeechQ4G32::store(const float* src) {
  for (uint32_t g = 0; g < 2; ++g, src += 32) {
    // Point the larger side of the signed range at the largest magnitude.
#if defined(SYLM_SPEECH_ARM64)
    // Find the first extremum as in the signed scalar scan, including ties.
    float32x4_t magnitude = {};
    for (unsigned i = 0; i < 32; i += 4)
      magnitude = vmaxq_f32(magnitude,vabsq_f32(vld1q_f32(src+i)));
    const float largest = vmaxvq_f32(magnitude);
    float peak = 0.f;
    for (unsigned i = 0; i < 32; ++i) {
      if (std::abs(src[i]) != largest) continue;
      peak = src[i];
      break;
    }
    const float inv = peak == 0.f ? 0.f : -8.f/peak;
    float codes[32];
    for (unsigned i = 0; i < 32; i += 4) {
      auto k = vrndiq_f32(vmulq_n_f32(vld1q_f32(src+i),inv));
      k = vmaxq_f32(vdupq_n_f32(-8.f),vminq_f32(vdupq_n_f32(7.f),k));
      vst1q_f32(codes+i,k);
    }
    // Codes and their squared sum are exact. Preserve the low/high order
    // for the non-integral product reduction used for the scale.
    float cross = 0.f, power = 0.f;
    for (uint32_t i = 0; i < 16; ++i) {
      const float lo = codes[i], hi = codes[i+16];
      cross += src[i]*lo;
      cross += src[i+16]*hi;
      power += lo*lo+hi*hi;
      q[16*g+i] = uint8_t((int(lo)+8) | ((int(hi)+8)<<4));
    }
#else
    float peak = 0.f;
    for (unsigned i = 0; i < 32; ++i)
      if (std::abs(src[i]) > std::abs(peak)) peak = src[i];
    const float inv = peak == 0.f ? 0.f : -8.f/peak;
    float cross = 0.f, power = 0.f;
    auto code = [&](unsigned i) {
      const float k = std::clamp(std::nearbyint(src[i]*inv), -8.f, 7.f);
      cross += src[i]*k;
      power += k*k;
      return int(k)+8;
    };
    for (uint32_t i = 0; i < 16; ++i) {
      const int low = code(i);
      const int high = code(i+16);
      q[16*g+i] = uint8_t(low | (high << 4));
    }
#endif
    // Least-squares scale for the actual codes, including clipped values.
    scale[g] = fp32_to_fp16(power ? cross/power : 0.f);
  }
}

float songyan::SpeechQ4G32::dot(const QuantQuery<64>& query) const {
  const QMatrix row{q, {nullptr}, scale, 1, 64, 32, true};
  float sum = 0.f;
  for (uint32_t g = 0; g < 2; ++g)
    sum += dot_q4_g32_row(q+16*g, row, g, query.q+32*g,
                          query.scale[g], query.values+32*g, 32);
  return sum;
}

void songyan::SpeechQ4G32::accumulate(float* out, float weight) const {
  for (uint32_t g = 0; g < 2; ++g, out += 32) {
    const float w = weight*fp16_to_fp32(scale[g]);
    for (uint32_t i = 0; i < 16; ++i) {
      const uint8_t pair = q[16*g+i];
      out[i] += (int(pair & 15)-8)*w;
      out[i+16] += (int(pair >> 4)-8)*w;
    }
  }
}

void songyan::QMatrix::unpack_group32_row(uint32_t index, float* dst) const {
  const size_t base = size_t(index) * (cols / 32);
  for (uint32_t g = 0; g < cols / 32; ++g, dst += 32) {
    const float s = read_scale(*this, base + g);
    const auto* row = data + 16 * (base + g);
    for (uint32_t i = 0; i < 16; ++i) {
      dst[i] = (int(row[i] & 15) - 8) * s;
      dst[16+i] = (int(row[i] >> 4) - 8) * s;
    }
  }
}

void songyan::parallel_chunks(uint32_t count, uint32_t grain, ChunkFn run, void* context) {
  SylmThreadPool::instance().parallel_for_chunks(count, grain, [=](uint32_t first, uint32_t end) {
    run(context, first, end);
  });
}

// The residual is small enough to read in full at beam width two.
// Its two projections share the base matrix's quantized activations.
// Reuse a tile for up to four frames, in the same accumulation order.
template<unsigned Rank, unsigned Frames>
static void add_english_rows(const songyan::QMatrix& m, const songyan::QuantScratch& q,
                            const float* x, float* y, uint32_t first, uint32_t batch) {
  const auto& update = m.english;
  float latent[Frames][Rank];
  for (unsigned j = 0; j < Frames; ++j) {
    const uint32_t frame = first + j;
    const auto* input = q.q.data() + size_t(frame)*m.cols;
    const float scale = batch == 1 ? q.single_scale : q.scales[frame];
#if defined(SYLM_RUNTIME_DOTPROD)
    if (cpu_has_dotprod()) {
      for (unsigned k = 0; k < Rank; k += 2) {
        dot_q8_2rows_dotprod(update.down+k*m.cols, update.scales[k],
                            update.down+(k+1)*m.cols, update.scales[k+1],
                            input, scale, m.cols, &latent[j][k], &latent[j][k+1]);
      }
      continue;
    }
#endif
    for (unsigned k = 0; k < Rank; ++k) {
      latent[j][k] = dot_q8_row(update.down+k*m.cols, update.scales[k], input, scale,
                                x+size_t(frame)*m.cols, m.cols);
    }
  }
  using Tile = songyan::EnglishDelta::Tile<Rank>;
  static_assert(sizeof(Tile) == 16*(sizeof(float)+Rank));
  const auto* tiles = reinterpret_cast<const Tile*>(update.up);
  for (uint32_t row = 0; row < m.rows; row += 16) {
    const auto& tile = tiles[row/16];
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t sums[Frames][4]{};
    for (unsigned k = 0; k < Rank; ++k) {
      const auto block = vld1q_s8(tile.weights[k]);
      const auto lo = vmovl_s8(vget_low_s8(block)), hi = vmovl_s8(vget_high_s8(block));
      const float32x4_t weights[4] = {
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))),
      };
      for (unsigned j = 0; j < Frames; ++j)
        for (unsigned a = 0; a < 4; ++a)
          sums[j][a] = vfmaq_n_f32(sums[j][a], weights[a], latent[j][k]);
    }
    for (unsigned a = 0; a < 4; ++a) {
      const auto scale = vld1q_f32(tile.scales+a*4);
      for (unsigned j = 0; j < Frames; ++j) {
        auto* dst = y+size_t(first+j)*m.rows+row+a*4;
        vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), sums[j][a], scale));
      }
    }
#else
    for (unsigned j = 0; j < Frames; ++j) {
      auto* dst = y+size_t(first+j)*m.rows+row;
      for (unsigned a = 0; a < 16; ++a) {
        float sum = 0;
        for (unsigned k = 0; k < Rank; ++k) sum += latent[j][k]*tile.weights[k][a];
        dst[a] += sum*tile.scales[a];
      }
    }
#endif
  }
}

template<unsigned Rank>
static void add_english(const songyan::QMatrix& m, const songyan::QuantScratch& q,
                        const float* x, float* y, uint32_t batch) {
  uint32_t first = 0;
  for (; first + 4 <= batch; first += 4) add_english_rows<Rank, 4>(m, q, x, y, first, batch);
  if (first + 2 <= batch) {
    add_english_rows<Rank, 2>(m, q, x, y, first, batch);
    first += 2;
  }
  if (first < batch) add_english_rows<Rank, 1>(m, q, x, y, first, batch);
}

void songyan::QuantScratch::multiply(const QMatrix& m, const float* x, float* y, uint32_t batch) {
  project(m, x, y, batch);
  // The projection has several fast paths, including I8MM audio tiles.
  // All of them leave the same row-wise activations available here.
  if (!m.english.down) return;
  if (m.english.rank == 8) add_english<8>(m, *this, x, y, batch);
  else add_english<16>(m, *this, x, y, batch);
}

void songyan::QuantScratch::project(const QMatrix& m, const float* x, float* y, uint32_t batch) {
  size_t count = static_cast<size_t>(batch) * m.cols;
  if (q.size() < count) q.resize(count);
  if (batch == 1) {
    single_scale = matvec_q(m, x, q.data(), y);
    return;
  }
  if (pack.size() < count) pack.resize(count);
  if (scales.size() < batch) scales.resize(batch);
#if defined(SYLM_SPEECH_ARM64)
  // The acoustic tiles have 24 or 96 frames. Keep a six-frame panel
  // together, using the existing activation scratch.
  if (batch >= 6 && !(batch % 6) && m.is_int4 && m.scales_f16 &&
      !(m.rows % 4) && !(m.cols % 128) && m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    quantize_batch(x, batch, m.cols, q.data(), scales.data());
    for (uint32_t j = 0; j < batch; j += 6) {
      auto* dst = pack.data()+size_t(j)*m.cols;
      for (uint32_t g = 0; g < m.cols/16; ++g) {
        for (unsigned p = 0; p < 3; ++p) {
          const auto* a = q.data()+size_t(j+2*p)*m.cols+16*g;
          const auto left = vreinterpretq_s64_s8(vld1q_s8(a));
          const auto right = vreinterpretq_s64_s8(vld1q_s8(a+m.cols));
          vst1q_s8(dst+16*(6*g+p),vreinterpretq_s8_s64(vzip1q_s64(left,right)));
          vst1q_s8(dst+16*(6*g+p+3),vreinterpretq_s8_s64(vzip2q_s64(left,right)));
        }
      }
    }
    parallel_chunks(m.rows/4, 16, [&](uint32_t first, uint32_t last) {
      Q4RowPair packed[2];
      for (uint32_t i = 4*first; i < 4*last; i += 4) {
        packed[0].unpack<true>(m, i);
        packed[1].unpack<true>(m, i+2);
        for (uint32_t j = 0; j < batch; j += 6)
          project_q4_tile<false, 2, 3>(packed, pack.data()+size_t(j)*m.cols,
                                       scales.data()+j, m.cols, m.rows, y+size_t(j)*m.rows+i);
      }
    });
    return;
  }
#endif
  quantize_batch(x, batch, m.cols, q.data(), scales.data(), pack.data());
#if defined(SYLM_SPEECH_ARM64)
  if ((batch == 2 || batch == 3) && m.is_int4 && m.scales_f16 && !(m.cols % 128) &&
      m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    const auto project = batch == 2
        ? (m.has_scale_delta ? project_q4_beam<true, false> : project_q4_beam<false, false>)
        : (m.has_scale_delta ? project_q4_beam<true, true> : project_q4_beam<false, true>);
    parallel_chunks(m.rows/2, 32, [&](uint32_t first, uint32_t end) {
      project(m, q.data(), pack.data(), scales.data(), 2*first, 2*end, y);
    });
    // The output table has an odd number of entries. Use the ordinary single
    // row reduction for just the last one.
    if (m.rows & 1u)
      matmul_q4_i8mm_range<false>(m, x, q.data(), pack.data(), scales.data(), batch,
                                  m.rows-1, m.rows, y);
    return;
  }
#endif
  matmul_q_batch_prequant(m, x, q.data(), scales.data(), batch, y, pack.data());
}

void songyan::Rank8Delta::add(const QuantScratch& scratch, const QMatrix& base, const float* x,
                              float* y, uint32_t batch, uint32_t first) const {
  // Consume the base projection's quantized input before another projection
  // reuses its scratch space. The intermediate eight values stay in float.
  for (uint32_t b = 0; b < batch; ++b) {
    const size_t start = size_t(b)*base.cols;
    const float scale = batch == 1 ? scratch.single_scale : scratch.scales[b];
    float mid[8];
    for (uint32_t i = 0; i < 8; ++i) {
      mid[i] = dot_q8_row(down + i*base.cols, fp16_to_fp32(down_scales[i]),
                          scratch.q.data()+start, scale, x+start, base.cols);
    }
    for (uint32_t j = 0; j < base.rows; ++j) {
      const int8_t* row = up + 8*(first+j);
      float sum = 0.f;
      for (uint32_t i = 0; i < 8; ++i) sum += mid[i]*row[i];
      *y++ += sum*fp16_to_fp32(up_scales[first+j]);
    }
  }
}

void songyan::QuantScratch::prefill(const QMatrix& m, const float* x, float* y, uint32_t batch) {
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
  if (batch > 1 && m.cols <= kMaxBatchedCols && !(m.cols % 8) && cpu_has_i8mm()) {
    const size_t count = size_t(batch)*m.cols;
    q.resize(count);
    pack.resize(count);
    scales.resize(batch);
    quantize_batch(x, batch, m.cols, q.data(), scales.data(), pack.data());
    if (m.is_int4) matmul_q4_i8mm<true>(m, x, q.data(), pack.data(), scales.data(), batch, y);
    else matmul_q8_i8mm<true>(m, x, q.data(), pack.data(), scales.data(), batch, y);
    return;
  }
#endif
  uint32_t b = 0;
#if defined(SYLM_SPEECH_ARM64) && (defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD))
  // The dictation prompt and audio tiles must round like individually
  // generated tokens. Leave the last one to three frames to that same path.
  bool eligible = batch >= 4 && m.cols <= kMaxBatchedCols && !(m.rows%4) &&
                  (m.is_int4 ? m.scales_f16 && !(m.cols%128) : !(m.cols%16));
#if defined(SYLM_RUNTIME_DOTPROD)
  eligible = eligible && cpu_has_dotprod();
#endif
  if (eligible) {
    b = batch - batch%4;
    const auto count = size_t(b)*m.cols;
    if (q.size() < count) q.resize(count);
    if (scales.size() < b) scales.resize(b);
    quantize_batch(x, b, m.cols, q.data(), scales.data());
    parallel_chunks(m.rows/4, 12, [&](uint32_t first, uint32_t last) {
      if (m.is_int4)
        project_q4_window<true>(m, q.data(), scales.data(), b, 4*first, 4*last, y);
      else
        project_q8_prefill(m, q.data(), scales.data(), b, 4*first, 4*last, y);
    });
  }
#endif
  for (; b < batch; ++b) multiply(m, x + b*m.cols, y + b*m.rows);
}

#if !defined(SONGYAN_QUANT_KERNELS_ONLY)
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
  std::vector<std::string_view> id_to_bytes;
  std::unordered_map<std::string_view, uint32_t> ascii_map;
  // The Chinese vocabulary is read-only. A sorted list of token IDs avoids
  // a heap allocation per character and keeps lookups on the mapped bytes.
  std::vector<uint32_t> unicode_ids;
  uint32_t unicode_id(std::string_view bytes) const {
    auto it = std::lower_bound(unicode_ids.begin(), unicode_ids.end(), bytes,
                               [&](uint32_t id, auto value) { return id_to_bytes[id] < value; });
    return it != unicode_ids.end() && id_to_bytes[*it] == bytes ? *it : 0;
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
      if (id >= kByteOffset && id < id_to_bytes.size()) {
        s.append(id_to_bytes[id]);
      }
    }
    return s;
  }
};

struct sylm_session {
  const sylm_model* model = nullptr;

  // Prefill and trie expansion write every lane of a row before it can be read.
  // Touch only used rows so unused history and beam slots stay off the dirty-page budget.
  std::unique_ptr<uint16_t[]> k_cache;
  std::unique_ptr<uint16_t[]> v_cache;
  std::unique_ptr<uint16_t[]> conv_hist;  // [n_layers * max_seq_len * d_model] if use_conv1d
  std::vector<uint32_t> cached_ids;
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
  std::vector<float> b_x;
  std::vector<float> b_xb;
  std::vector<float> b_q;
  std::vector<float> b_k;
  std::vector<float> b_v;
  std::vector<float> b_v0;
  std::vector<float> b_attn;
  std::vector<float> b_gate;
  std::vector<float> b_up;
  std::vector<int8_t> b_qx;
  std::vector<int8_t> b_qx_pack;
  std::vector<float> b_xs;
  std::vector<uint16_t> b_conv;
  std::vector<uint16_t> b_k16;
  std::vector<uint16_t> b_v16;

  struct TrieNode {
    uint32_t token_id;
    uint32_t pos;
    int32_t parent;  // -1 => child of cached_ids[base_pos - 1]
  };

  // Persistent multi-step trie pool for zero-copy KV sharing across keystrokes and beam steps.
  struct BeamPool {
    uint32_t max_nodes = 0;
    std::vector<TrieNode> nodes;
    std::unique_ptr<uint16_t[]> k_pool;     // [n_layers * max_nodes * kv_dim]
    std::unique_ptr<uint16_t[]> v_pool;     // [n_layers * max_nodes * kv_dim]
    std::unique_ptr<uint16_t[]> conv_pool;  // [n_layers * max_nodes * d_model] if use_conv1d

    void ensure_capacity(uint32_t need_nodes, uint32_t n_layers, uint32_t kv_dim, uint32_t d_model,
                         bool use_conv1d) {
      if (max_nodes >= need_nodes && k_pool) return;
      max_nodes = need_nodes;
      nodes.clear();
      nodes.reserve(max_nodes);
      k_pool = std::make_unique_for_overwrite<uint16_t[]>(
          static_cast<size_t>(n_layers) * max_nodes * kv_dim);
      v_pool = std::make_unique_for_overwrite<uint16_t[]>(
          static_cast<size_t>(n_layers) * max_nodes * kv_dim);
      if (use_conv1d) {
        conv_pool = std::make_unique_for_overwrite<uint16_t[]>(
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
  std::vector<float> cand_hiddens;
  bool cand_pool_valid = false;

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

  void invalidate_ephemeral_caches() {
    cand_pool_valid = false;
    // Once a phrase is committed, its private branches will never be read
    // again. Avoid pinning a full trie throughout prediction and idle time.
    if (cand_pool.nodes.size() > 32) {
      cand_pool.release();
      std::vector<float>().swap(cand_hiddens);
    }
    cand_pool.nodes.clear();
    cand_edge_to_node.clear();
    cand_hiddens.clear();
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
      k_cache = std::make_unique_for_overwrite<uint16_t[]>(kv_total);
      v_cache = std::make_unique_for_overwrite<uint16_t[]>(kv_total);
    }
    if (model->use_conv1d && !conv_hist) {
      conv_hist = std::make_unique_for_overwrite<uint16_t[]>(
          static_cast<size_t>(h.n_layers) * h.max_seq_len * h.d_model);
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
    const uint32_t n_rep = H / KVH;

    // 1. Dequantize token embedding row (always INT8)
    const int8_t* erow = reinterpret_cast<const int8_t*>(model->tok_emb.data) +
                         static_cast<size_t>(token_id) * D;
    float escale = model->tok_emb.scales[token_id];
    for (uint32_t i = 0; i < D; ++i) x[i] = static_cast<float>(erow[i]) * escale;

    const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
    const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    // 2. Transformer layers
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      const auto& lw = model->layers[l];
      rms_norm(x.data(), lw.attn_norm, h.rms_norm_eps, D, xb.data());

      // Optional Causal Depthwise Conv1d (k=3) residual local n-gram mixer (FP16 history)
      if (model->use_conv1d) {
        size_t conv_layer_off = static_cast<size_t>(l) * h.max_seq_len * D;
        uint16_t* cur_c = conv_hist.get() + conv_layer_off + static_cast<size_t>(pos) * D;
        for (uint32_t d = 0; d < D; ++d) cur_c[d] = fp32_to_fp16(xb[d]);
        const uint16_t* prev1 = (pos >= 1) ? (cur_c - D) : nullptr;
        const uint16_t* prev2 = (pos >= 2) ? (cur_c - 2 * D) : nullptr;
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

      // Head-major KV cache layout: [layer][kv_head][pos][head_dim] so attention streams contiguous
      // cache lines per head without jumping by KVD stride across other heads.
      const size_t head_stride = static_cast<size_t>(h.max_seq_len) * HD;
      const size_t layer_off = static_cast<size_t>(l) * KVH * head_stride;
      for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
        const size_t off = layer_off + static_cast<size_t>(kvh) * head_stride + static_cast<size_t>(pos) * HD;
        fp32_to_fp16_vec(k.data() + static_cast<size_t>(kvh) * HD, k_cache.get() + off, HD);
        fp32_to_fp16_vec(v.data() + static_cast<size_t>(kvh) * HD, v_cache.get() + off, HD);
      }

      std::fill(attn_out.begin(), attn_out.end(), 0.0f);
      for (uint32_t head = 0; head < H; ++head) {
        const float* qh = q.data() + head * HD;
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
        float* oh = attn_out.data() + head * HD;
        for (uint32_t t = 0; t <= pos; ++t) {
          float w = attn_scores[t] * inv_sum;
          axpy_f32_f16(oh, w, v_head + static_cast<size_t>(t) * HD, HD);
        }
      }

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

  // Batched forward over a prefix trie of N tokens extending cached_ids[0..base_pos-1].
  // Nodes MUST be in topological order (parent < u). Reads every weight matrix ONCE per layer
  // across all N nodes instead of N times, matching step_token numerically.
  void forward_trie_batch(const TrieNode* nodes, uint32_t N, uint32_t base_pos,
                          bool commit_to_cache, float* out_hiddens) {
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
    const uint32_t max_cols = std::max(D, FF);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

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
    if (model->use_conv1d) ensure_vec(b_conv, static_cast<size_t>(N) * D);
    ensure_vec(b_k16, static_cast<size_t>(N) * KVD);
    ensure_vec(b_v16, static_cast<size_t>(N) * KVD);

    // 1. Dequantize token embeddings for all N nodes
    for (uint32_t u = 0; u < N; ++u) {
      uint32_t tid = nodes[u].token_id;
      const int8_t* erow =
          reinterpret_cast<const int8_t*>(model->tok_emb.data) + static_cast<size_t>(tid) * D;
      float escale = model->tok_emb.scales[tid];
      float* dst = b_x.data() + static_cast<size_t>(u) * D;
      for (uint32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(erow[i]) * escale;
    }

    // Precompute ancestor chain for each trie node once (at most max_seq_len entries)
    std::vector<uint32_t> anc_nodes;
    anc_nodes.reserve(h.max_seq_len);

    // 2. Transformer layers
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      const auto& lw = model->layers[l];

      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.attn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }

      if (model->use_conv1d) {
        size_t conv_layer_off = static_cast<size_t>(l) * h.max_seq_len * D;
        const uint16_t* hist_base = conv_hist.get() + conv_layer_off;
        for (uint32_t u = 0; u < N; ++u) {
          const float* raw_xb = b_xb.data() + static_cast<size_t>(u) * D;
          uint16_t* cur_c = b_conv.data() + static_cast<size_t>(u) * D;
          for (uint32_t d = 0; d < D; ++d) cur_c[d] = fp32_to_fp16(raw_xb[d]);
          if (commit_to_cache) {
            std::memcpy(conv_hist.get() + conv_layer_off + static_cast<size_t>(nodes[u].pos) * D,
                        cur_c, D * sizeof(uint16_t));
          }
        }
        const float* cw = lw.local_conv;
        for (uint32_t u = 0; u < N; ++u) {
          const uint32_t pos = nodes[u].pos;
          const int32_t p1 = nodes[u].parent;
          const uint16_t* prev1 = nullptr;
          const uint16_t* prev2 = nullptr;
          if (p1 >= 0) {
            prev1 = b_conv.data() + static_cast<size_t>(p1) * D;
            int32_t p2 = nodes[p1].parent;
            if (p2 >= 0) {
              prev2 = b_conv.data() + static_cast<size_t>(p2) * D;
            } else if (pos >= 2) {
              prev2 = hist_base + static_cast<size_t>(pos - 2) * D;
            }
          } else {
            if (pos >= 1) prev1 = hist_base + static_cast<size_t>(pos - 1) * D;
            if (pos >= 2) prev2 = hist_base + static_cast<size_t>(pos - 2) * D;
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

      // Quantize b_xb ONCE and share across Wq, Wk, Wv
      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.wq, b_xb.data(), b_qx.data(), b_xs.data(), N, b_q.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.wk, b_xb.data(), b_qx.data(), b_xs.data(), N, b_k.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.wv, b_xb.data(), b_qx.data(), b_xs.data(), N, b_v.data(),
                              b_qx_pack.data());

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

      const size_t head_stride = static_cast<size_t>(h.max_seq_len) * HD;
      const size_t layer_off = static_cast<size_t>(l) * KVH * head_stride;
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
        const uint32_t pos = nodes[u].pos;
        const float* cos_row = model->rope_cos.data() + static_cast<size_t>(pos) * (HD / 2);
        const float* sin_row = model->rope_sin.data() + static_cast<size_t>(pos) * (HD / 2);
        apply_rope_vec(qu, H, HD, cos_row, sin_row);
        apply_rope_vec(ku, KVH, HD, cos_row, sin_row);

        uint16_t* k16_dst = b_k16.data() + static_cast<size_t>(u) * KVD;
        uint16_t* v16_dst = b_v16.data() + static_cast<size_t>(u) * KVD;
        fp32_to_fp16_vec(ku, k16_dst, KVD);
        fp32_to_fp16_vec(vu, v16_dst, KVD);
        if (commit_to_cache) {
          for (uint32_t kvh = 0; kvh < KVH; ++kvh) {
            const size_t off =
                layer_off + static_cast<size_t>(kvh) * head_stride + static_cast<size_t>(pos) * HD;
            std::memcpy(k_cache.get() + off, k16_dst + static_cast<size_t>(kvh) * HD,
                        HD * sizeof(uint16_t));
            std::memcpy(v_cache.get() + off, v16_dst + static_cast<size_t>(kvh) * HD,
                        HD * sizeof(uint16_t));
          }
        }
      }

      // Causal GQA attention per trie node over cached context [0..base_pos-1] + ancestor chain
      std::fill(b_attn.begin(), b_attn.begin() + static_cast<size_t>(N) * D, 0.0f);
      const uint16_t* kc_base = k_cache.get() + layer_off;
      const uint16_t* vc_base = v_cache.get() + layer_off;
      for (uint32_t u = 0; u < N; ++u) {
        anc_nodes.clear();
        for (int32_t cur = static_cast<int32_t>(u); cur >= 0; cur = nodes[cur].parent) {
          anc_nodes.push_back(static_cast<uint32_t>(cur));
        }
        const uint32_t n_anc = static_cast<uint32_t>(anc_nodes.size());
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
            attn_scores[t] = sc;
            if (sc > max_s) max_s = sc;
          }
          for (uint32_t a = 0; a < n_anc; ++a) {
            const uint16_t* kh = b_k16.data() + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
            float sc = dot_f32_f16(qh, kh, HD) * inv_sqrt_hd;
            attn_scores[base_pos + a] = sc;
            if (sc > max_s) max_s = sc;
          }
          float sum_exp = 0.0f;
          for (uint32_t t = 0; t < tot_k; ++t) {
            float e = std::exp(attn_scores[t] - max_s);
            attn_scores[t] = e;
            sum_exp += e;
          }
          float inv_sum = 1.0f / sum_exp;
          float* oh = au + head * HD;
          for (uint32_t t = 0; t < base_pos; ++t) {
            float w = attn_scores[t] * inv_sum;
            axpy_f32_f16(oh, w, v_head + static_cast<size_t>(t) * HD, HD);
          }
          for (uint32_t a = 0; a < n_anc; ++a) {
            float w = attn_scores[base_pos + a] * inv_sum;
            const uint16_t* vh = b_v16.data() + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
            axpy_f32_f16(oh, w, vh, HD);
          }
        }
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
      matmul_q_batch_prequant(lw.w_gate, b_xb.data(), b_qx.data(), b_xs.data(), N, b_gate.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.w_up, b_xb.data(), b_qx.data(), b_xs.data(), N, b_up.data(),
                              b_qx_pack.data());
      size_t tot_ff = static_cast<size_t>(N) * FF;
      for (size_t i = 0; i < tot_ff; ++i) {
        float g = b_gate[i];
        b_gate[i] = (g / (1.0f + std::exp(-g))) * b_up[i];
      }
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

  // Parents always precede children, so processing consecutive groups
  // bounds transient projection buffers without discarding shared prefixes.
  static constexpr uint32_t kBatchRows = 32;

  void step_pool_batch(BeamPool& pool, uint32_t start_idx, uint32_t N, uint32_t base_pos,
                       float* out_hiddens) {
    for (uint32_t off = 0; off < N; off += kBatchRows) {
      step_pool_chunk(pool, start_idx + off, std::min(kBatchRows, N - off), base_pos,
                      out_hiddens + static_cast<size_t>(off) * model->hdr.d_model);
    }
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
    const uint32_t max_cols = std::max(D, FF);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
    const TrieNode* all_nodes = pool.nodes.data();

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

    for (uint32_t u = 0; u < N; ++u) {
      uint32_t tid = all_nodes[start_idx + u].token_id;
      const int8_t* erow =
          reinterpret_cast<const int8_t*>(model->tok_emb.data) + static_cast<size_t>(tid) * D;
      float escale = model->tok_emb.scales[tid];
      float* dst = b_x.data() + static_cast<size_t>(u) * D;
      for (uint32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(erow[i]) * escale;
    }

    std::vector<uint32_t> anc_nodes;
    anc_nodes.reserve(h.max_seq_len);

    for (uint32_t l = 0; l < h.n_layers; ++l) {
      const auto& lw = model->layers[l];
      for (uint32_t u = 0; u < N; ++u) {
        rms_norm(b_x.data() + static_cast<size_t>(u) * D, lw.attn_norm, h.rms_norm_eps, D,
                 b_xb.data() + static_cast<size_t>(u) * D);
      }

      if (model->use_conv1d) {
        const size_t hist_off = static_cast<size_t>(l) * h.max_seq_len * D;
        const size_t pool_conv_off = static_cast<size_t>(l) * pool.max_nodes * D;
        const uint16_t* hist_base = conv_hist.get() + hist_off;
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
              prev2 = hist_base + static_cast<size_t>(pos - 2) * D;
            }
          } else {
            if (pos >= 1) prev1 = hist_base + static_cast<size_t>(pos - 1) * D;
            if (pos >= 2) prev2 = hist_base + static_cast<size_t>(pos - 2) * D;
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
      matmul_q_batch_prequant(lw.wq, b_xb.data(), b_qx.data(), b_xs.data(), N, b_q.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.wk, b_xb.data(), b_qx.data(), b_xs.data(), N, b_k.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.wv, b_xb.data(), b_qx.data(), b_xs.data(), N, b_v.data(),
                              b_qx_pack.data());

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
      for (uint32_t u = 0; u < N; ++u) {
        anc_nodes.clear();
        for (int32_t cur = static_cast<int32_t>(start_idx + u); cur >= 0;
             cur = all_nodes[cur].parent) {
          anc_nodes.push_back(static_cast<uint32_t>(cur));
        }
        const uint32_t n_anc = static_cast<uint32_t>(anc_nodes.size());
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
            attn_scores[t] = sc;
            if (sc > max_s) max_s = sc;
          }
          for (uint32_t a = 0; a < n_anc; ++a) {
            const uint16_t* kh = pk_base + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
            float sc = dot_f32_f16(qh, kh, HD) * inv_sqrt_hd;
            attn_scores[base_pos + a] = sc;
            if (sc > max_s) max_s = sc;
          }
          float sum_exp = 0.0f;
          for (uint32_t t = 0; t < tot_k; ++t) {
            float e = std::exp(attn_scores[t] - max_s);
            attn_scores[t] = e;
            sum_exp += e;
          }
          float inv_sum = 1.0f / sum_exp;
          float* oh = au + head * HD;
          for (uint32_t t = 0; t < base_pos; ++t) {
            float w = attn_scores[t] * inv_sum;
            axpy_f32_f16(oh, w, v_head + static_cast<size_t>(t) * HD, HD);
          }
          for (uint32_t a = 0; a < n_anc; ++a) {
            float w = attn_scores[base_pos + a] * inv_sum;
            const uint16_t* vh = pv_base + static_cast<size_t>(anc_nodes[a]) * KVD + kvh * HD;
            axpy_f32_f16(oh, w, vh, HD);
          }
        }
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
      quantize_batch(b_xb.data(), N, D, b_qx.data(), b_xs.data(), b_qx_pack.data());
      matmul_q_batch_prequant(lw.w_gate, b_xb.data(), b_qx.data(), b_xs.data(), N, b_gate.data(),
                              b_qx_pack.data());
      matmul_q_batch_prequant(lw.w_up, b_xb.data(), b_qx.data(), b_xs.data(), N, b_up.data(),
                              b_qx_pack.data());
      size_t tot_ff = static_cast<size_t>(N) * FF;
      for (size_t i = 0; i < tot_ff; ++i) {
        float g = b_gate[i];
        b_gate[i] = (g / (1.0f + std::exp(-g))) * b_up[i];
      }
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

static sylm_model_t* sylm_model_from_mmap_ptr(
    void* ptr, size_t fsize, sylm_load_status_t* out_status) {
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
  uint32_t grp_sz = (h.version >= 2 && h.qat_group_size > 0) ? h.qat_group_size : 32;

  const uint8_t* base = static_cast<const uint8_t*>(ptr);
  const uint8_t* tok_ptr = base + h.tok_offset;
  size_t len_table_bytes = static_cast<size_t>(h.vocab_size) * sizeof(uint16_t);
  if (len_table_bytes > h.tok_size) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);

  try {
    std::vector<uint16_t> lens(h.vocab_size);
    std::memcpy(lens.data(), tok_ptr, len_table_bytes);
    size_t cur = len_table_bytes;
    model->id_to_bytes.resize(h.vocab_size);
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
      model->id_to_bytes[i] = tok;
    }
    std::sort(model->unicode_ids.begin(), model->unicode_ids.end(), [&](uint32_t a, uint32_t b) {
      auto x = model->id_to_bytes[a], y = model->id_to_bytes[b];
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

    if (!take_q8(h.vocab_size, h.d_model, model->tok_emb)) {
      return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
    }
    model->layers.resize(h.n_layers);
    for (uint32_t l = 0; l < h.n_layers; ++l) {
      auto& lw = model->layers[l];
      lw.attn_norm = take_fp32(h.d_model);
      if (!lw.attn_norm) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      if (model->use_conv1d) {
        lw.local_conv = take_fp32(static_cast<size_t>(h.d_model) * conv_k);
        if (!lw.local_conv) return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(h.d_model, h.d_model, lw.wq)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(model->kv_dim, h.d_model, lw.wk)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(model->kv_dim, h.d_model, lw.wv)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(h.d_model, h.d_model, lw.wo)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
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
      if (!take_linear(h.d_ff, h.d_model, lw.w_gate)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(h.d_ff, h.d_model, lw.w_up)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
      if (!take_linear(h.d_model, h.d_ff, lw.w_down)) {
        return fail(SYLM_LOAD_CORRUPT_OR_INCOMPATIBLE);
      }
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
  } catch (const std::bad_alloc&) {
    return fail(SYLM_LOAD_OUT_OF_MEMORY);
  }

  if (out_status) *out_status = SYLM_LOAD_OK;
  return model.release();
}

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

SYLM_API void sylm_session_trim_memory(sylm_session_t* session) {
  if (!session) return;
  session->cached_ids.clear();
  session->k_cache.reset();
  session->v_cache.reset();
  session->conv_hist.reset();
  std::vector<float>().swap(session->b_x);
  std::vector<float>().swap(session->b_xb);
  std::vector<float>().swap(session->b_q);
  std::vector<float>().swap(session->b_k);
  std::vector<float>().swap(session->b_v);
  std::vector<float>().swap(session->b_v0);
  std::vector<float>().swap(session->b_attn);
  std::vector<float>().swap(session->b_gate);
  std::vector<float>().swap(session->b_up);
  std::vector<int8_t>().swap(session->b_qx);
  std::vector<int8_t>().swap(session->b_qx_pack);
  std::vector<float>().swap(session->b_xs);
  std::vector<uint16_t>().swap(session->b_conv);
  std::vector<uint16_t>().swap(session->b_k16);
  std::vector<uint16_t>().swap(session->b_v16);
  session->invalidate_ephemeral_caches();
  session->cand_pool.release();
  session->tier3_pool.release();
  session->pred_pool.release();
  std::unordered_map<uint64_t, int32_t>().swap(session->cand_edge_to_node);
  std::vector<float>().swap(session->cand_hiddens);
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
  size_t min_len = std::min(session->cached_ids.size(), ids.size());
  while (common < min_len && session->cached_ids[common] == ids[common]) {
    ++common;
  }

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
          const size_t dst_c = (static_cast<size_t>(l) * h.max_seq_len + u) * D;
          const size_t src_c =
              (static_cast<size_t>(l) * max_nodes + static_cast<size_t>(nid)) * D;
          std::memcpy(session->conv_hist.get() + dst_c,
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
    return static_cast<int>(session->cached_ids.size());
  }
  if (common == ids.size() && common > 0) {
    common = ids.size() - 1;
  }

  const size_t n_new = ids.size() - common;
  if (n_new == 1) {
    session->step_token(ids[common], static_cast<uint32_t>(common), session->last_hidden.data());
  } else {
    const uint32_t D = session->model->hdr.d_model;
    constexpr size_t kMaxChunk = 64;
    std::vector<sylm_session::TrieNode> nodes;
    std::vector<float> chunk_h;
    for (size_t off = 0; off < n_new; off += kMaxChunk) {
      const size_t cnt = std::min(kMaxChunk, n_new - off);
      const uint32_t base_pos = static_cast<uint32_t>(common + off);
      nodes.resize(cnt);
      for (size_t u = 0; u < cnt; ++u) {
        nodes[u] = {ids[base_pos + u], base_pos + static_cast<uint32_t>(u),
                    (u == 0) ? -1 : static_cast<int32_t>(u - 1)};
      }
      chunk_h.resize(cnt * D);
      session->forward_trie_batch(nodes.data(), static_cast<uint32_t>(cnt), base_pos,
                                  /*commit_to_cache=*/true, chunk_h.data());
      if (off + cnt == n_new) {
        std::memcpy(session->last_hidden.data(), chunk_h.data() + (cnt - 1) * D,
                    D * sizeof(float));
      }
    }
  }
  session->cached_ids = std::move(ids);
  return static_cast<int>(session->cached_ids.size());
}

SYLM_API int sylm_score_candidates(sylm_session_t* session, const char* const* candidates_utf8,
                                   size_t candidate_count, float* out_scores, int length_norm) {
  if (!session || !session->model || !candidates_utf8 || !out_scores) return -1;
  if (candidate_count == 0) return 0;
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
  const uint32_t base_pos = static_cast<uint32_t>(session->cached_ids.size());
  const uint32_t max_seq = session->model->hdr.max_seq_len;
  const uint32_t avail = (max_seq > base_pos) ? (max_seq - base_pos) : 1;
  const uint32_t D = session->model->hdr.d_model;

  std::vector<std::vector<uint32_t>> encoded(candidate_count);
  for (size_t c = 0; c < candidate_count; ++c) {
    const char* cstr = candidates_utf8[c];
    if (cstr && cstr[0] != '\0') {
      encoded[c] = session->model->encode(cstr, /*add_bos=*/false);
      if (encoded[c].size() > avail) encoded[c].resize(avail);
    }
  }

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
      const uint32_t total_n = static_cast<uint32_t>(session->cand_pool.nodes.size());
      session->cand_hiddens.resize(static_cast<size_t>(total_n) * D);
      session->step_pool_batch(session->cand_pool, start_idx, static_cast<uint32_t>(n_new),
                               base_pos,
                               session->cand_hiddens.data() + static_cast<size_t>(start_idx) * D);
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
    return 0;
  }

  // Fallback for oversized candidate batches (>kMaxTrieBatch unique trie nodes): bounded-RAM DFS.
  std::vector<size_t> order(candidate_count);
  for (size_t c = 0; c < candidate_count; ++c) order[c] = c;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return encoded[a] < encoded[b]; });

  std::vector<uint32_t> cached_prefix;
  std::vector<std::vector<float>> prefix_hiddens;
  prefix_hiddens.push_back(session->last_hidden);

  for (size_t idx : order) {
    const auto& cids = encoded[idx];
    if (cids.empty()) {
      out_scores[idx] = -1e9f;
      continue;
    }
    const size_t need_prefix = cids.size() - 1;
    size_t lcp = 0;
    size_t max_lcp = std::min(need_prefix, cached_prefix.size());
    while (lcp < max_lcp && cids[lcp] == cached_prefix[lcp]) {
      ++lcp;
    }

    cached_prefix.resize(lcp);
    prefix_hiddens.resize(lcp + 1);
    for (size_t j = lcp; j < need_prefix; ++j) {
      std::vector<float> h_next(D);
      session->step_token(cids[j], base_pos + static_cast<uint32_t>(j), h_next.data());
      cached_prefix.push_back(cids[j]);
      prefix_hiddens.push_back(std::move(h_next));
    }

    float total = 0.0f;
    for (size_t j = 0; j < cids.size(); ++j) {
      total += session->score_single_token_sn(prefix_hiddens[j].data(), cids[j]);
    }
    if (length_norm) total /= static_cast<float>(cids.size());
    out_scores[idx] = total;
  }
  return 0;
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
  if (session->cached_ids.empty()) {
    sylm_session_set_context(session, "", 0);
  }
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
    if (last_tid < session->model->id_to_bytes.size()) {
      const std::string_view last_s = session->model->id_to_bytes[last_tid];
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
  auto is_bad_ime_token = [&](uint32_t tid, bool allow_punct, bool is_step0) -> bool {
    if (tid < kByteOffset) return true;
    // Reject raw byte fallback tokens for control chars and non-ASCII bytes so beams never
    // emit incomplete UTF-8 fragments (which render as U+FFFD replacement diamonds in the UI).
    if (tid < kByteOffset + 256) {
      uint32_t b = tid - kByteOffset;
      if (b < 0x20 || b >= 0x7F) return true;
    }
    const std::string_view s = session->model->id_to_bytes[tid];
    if (!is_valid_utf8_ime_text(s)) return true;
    bool all_space = true;
    for (unsigned char c : s) {
      if (c != ' ') all_space = false;
    }
    if (all_space) return true;
    if (is_step0 && block_step0_ascii_word &&
        is_ascii_word_char(static_cast<unsigned char>(s.front()))) {
      return true;
    }
    if (!allow_punct) {
      if (s == "，" || s == "。" || s == "！" || s == "？" || s == "、" || s == "；" ||
          s == "：" || s == "," || s == "." || s == "!" || s == "?" || s == ":" || s == ";" ||
          s == "-" || s == " ") {
        return true;
      }
    }
    return false;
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
#endif  // !SONGYAN_QUANT_KERNELS_ONLY
