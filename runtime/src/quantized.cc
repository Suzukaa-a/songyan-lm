// Quantized matrix kernels and worker pool shared by the speech and keyboard models.
// The typing engine in sylm_engine.cc carries its own kernels, tuned for short batches.

#include "quantized.h"

#include <algorithm>
#include <atomic>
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
  const float* rx = x;
  float* ry = y;
  int8_t* rq = q.data();
  int8_t* rpack = pack.data();
  float* rscales = scales.data();
  uint32_t rem = batch;
#if defined(SYLM_SPEECH_ARM64)
  // The acoustic tiles have 24 or 96 frames. Keep six-frame panels
  // together, using the existing activation scratch, and peel any tail.
  if (batch >= 6 && m.is_int4 && m.scales_f16 &&
      !(m.rows % 4) && !(m.cols % 128) && m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    const uint32_t full = batch - (batch % 6);
    quantize_batch(x, full, m.cols, q.data(), scales.data());
    for (uint32_t j = 0; j < full; j += 6) {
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
        for (uint32_t j = 0; j < full; j += 6)
          project_q4_tile<false, 2, 3>(packed, pack.data()+size_t(j)*m.cols,
                                       scales.data()+j, m.cols, m.rows, y+size_t(j)*m.rows+i);
      }
    });
    rem = batch - full;
    if (!rem) return;
    rx += size_t(full)*m.cols;
    ry += size_t(full)*m.rows;
    rq += size_t(full)*m.cols;
    rpack += size_t(full)*m.cols;
    rscales += full;
    if (rem == 1) {
      rscales[0] = matvec_q(m, rx, rq, ry);
      return;
    }
  }
#endif
  quantize_batch(rx, rem, m.cols, rq, rscales, rpack);
#if defined(SYLM_SPEECH_ARM64)
  if ((rem == 2 || rem == 3) && m.is_int4 && m.scales_f16 && !(m.cols % 128) &&
      m.cols <= kMaxBatchedCols && cpu_has_i8mm()) {
    const auto project = rem == 2
        ? (m.has_scale_delta ? project_q4_beam<true, false> : project_q4_beam<false, false>)
        : (m.has_scale_delta ? project_q4_beam<true, true> : project_q4_beam<false, true>);
    parallel_chunks(m.rows/2, 32, [&](uint32_t first, uint32_t end) {
      project(m, rq, rpack, rscales, 2*first, 2*end, ry);
    });
    // The output table has an odd number of entries. Use the ordinary single
    // row reduction for just the last one.
    if (m.rows & 1u)
      matmul_q4_i8mm_range<false>(m, rx, rq, rpack, rscales, rem,
                                  m.rows-1, m.rows, ry);
    return;
  }
#endif
  matmul_q_batch_prequant(m, rx, rq, rscales, rem, ry, rpack);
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
