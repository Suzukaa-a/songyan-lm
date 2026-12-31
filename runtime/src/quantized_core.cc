// Shared quantized matrix kernels, activation quantization, and worker thread pool.

#include "quantized_core.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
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
#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <cerrno>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#endif
#endif
#endif

namespace songyan::quant {
namespace {

std::atomic<bool> g_android_two_cpu_override{false};
std::atomic<uint32_t> g_android_arm64_spin_us{0};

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
    int32x4_t a0 =
        vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx0 + off)), w_hi, vld1q_s8(qx0 + off + 16));
    int32x4_t a1 =
        vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx1 + off)), w_hi, vld1q_s8(qx1 + off + 16));
    int32x4_t a2 =
        vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx2 + off)), w_hi, vld1q_s8(qx2 + off + 16));
    int32x4_t a3 =
        vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(qx3 + off)), w_hi, vld1q_s8(qx3 + off + 16));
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

#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
template <bool Causal>
inline float32x4_t scale_int8_tile(int32x4_t dot, float32x4_t ws, float32x2_t xs) {
  const auto s = vcombine_f32(xs, xs);
  const auto value = vcvtq_f32_s32(dot);
  if constexpr (Causal) return vmulq_f32(value, vmulq_f32(ws, s));
  return vmulq_f32(vmulq_f32(value, ws), s);
}

template <bool Causal, unsigned Rows>
SYLM_I8MM_ATTR inline void project_q4_rows(Q4RowPair* packed, const QMatrix& mat, uint32_t first,
                                           const int8_t* x, const float* xs, uint32_t batch,
                                           float* out) {
  for (unsigned r = 0; r < Rows; ++r) packed[r].unpack(mat, first + 2 * r);
  uint32_t j = 0;
  for (; j + 4 <= batch; j += 4)
    project_q4_tile<Causal, Rows, 2>(packed, x + size_t(j) * mat.cols, xs + j, mat.cols, mat.rows,
                                     out + size_t(j) * mat.rows + first);
  if (j + 2 <= batch)
    project_q4_tile<Causal, Rows, 1>(packed, x + size_t(j) * mat.cols, xs + j, mat.cols, mat.rows,
                                     out + size_t(j) * mat.rows + first);
}
#endif

}  // namespace

struct SylmThreadPool::Impl {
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

  Impl() {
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
#if defined(__ANDROID__)
    // Speech runs off the UI thread and uses larger projections than typing.
    // One caller and one worker can share them even with two CPUs available.
    if (g_android_two_cpu_override.load(std::memory_order_relaxed) && hw == 2) return 2;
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
#if defined(__ANDROID__) && defined(__aarch64__)
        // ARM YIELD may finish before the next speech projection is ready.
        // Keep the existing poll budget on slower cores when configured.
        const uint32_t spin_us = g_android_arm64_spin_us.load(std::memory_order_relaxed);
        const auto deadline = spin_us
                                  ? (std::chrono::steady_clock::now() +
                                     std::chrono::microseconds(spin_us))
                                  : std::chrono::steady_clock::time_point{};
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
#if defined(__ANDROID__) && defined(__aarch64__)
          if (spin_us && s + 1 == polls && std::chrono::steady_clock::now() < deadline) {
            polls += 128;
          }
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

void SylmThreadPool::configure(ThreadPoolPolicy policy) {
  g_android_two_cpu_override.store(policy.android_two_cpu_override, std::memory_order_relaxed);
  g_android_arm64_spin_us.store(policy.android_arm64_spin_us, std::memory_order_relaxed);
}

ThreadPoolPolicy SylmThreadPool::current_policy() {
  return {g_android_two_cpu_override.load(std::memory_order_relaxed),
          g_android_arm64_spin_us.load(std::memory_order_relaxed)};
}

SylmThreadPool::SylmThreadPool() : impl_(new Impl()) {}

SylmThreadPool& SylmThreadPool::instance() {
  static SylmThreadPool* pool = new SylmThreadPool();
  return *pool;
}

uint32_t SylmThreadPool::num_threads() const { return impl_->num_threads_; }

void SylmThreadPool::parallel_for_chunks_raw(uint32_t total_units, uint32_t min_units_per_thread,
                                             uint32_t max_threads, ChunkTaskFn fn, void* ctx) {
  uint32_t cap = std::min(impl_->num_threads_, max_threads);
  if (cap <= 1 || total_units < min_units_per_thread * 2 || Impl::in_worker_) {
    fn(ctx, 0, total_units);
    return;
  }
  uint32_t active = std::min(cap, total_units / min_units_per_thread);
  if (active <= 1) {
    fn(ctx, 0, total_units);
    return;
  }
  // Lock-free guard so concurrent sessions never race on the shared pool; a second concurrent
  // caller simply executes inline without blocking or corrupting the active dispatch.
  if (impl_->busy_.test_and_set(std::memory_order_acquire)) {
    fn(ctx, 0, total_units);
    return;
  }
  struct BusyGuard {
    std::atomic_flag& flag;
    ~BusyGuard() { flag.clear(std::memory_order_release); }
  } guard{impl_->busy_};
  struct Ctx {
    uint32_t total;
    uint32_t active;
    ChunkTaskFn fn;
    void* user_ctx;
  } dispatch_ctx{total_units, active, fn, ctx};
  impl_->dispatch(
      active,
      [](void* raw, uint32_t tid) {
        const auto* c = static_cast<const Ctx*>(raw);
        uint32_t begin = (c->total * tid) / c->active;
        uint32_t end = (c->total * (tid + 1)) / c->active;
        if (begin < end) c->fn(c->user_ctx, begin, end);
      },
      &dispatch_ctx);
}

#if defined(SYLM_RUNTIME_DOTPROD)
bool cpu_has_dotprod() {
  static const bool has_dp = [] {
#if defined(__APPLE__)
    // A13 and A14 have SDOT without I8MM, and the generic iOS target enables neither.
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, nullptr, 0) == 0 &&
           value != 0;
#else
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
  }();
  return has_dp;
}

__attribute__((target("dotprod"))) float dot_q8_row_dotprod(const int8_t* w_row, float w_scale,
                                                            const int8_t* qx, float x_scale,
                                                            uint32_t cols) {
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

__attribute__((target("dotprod"))) void dot_q8_2rows_dotprod(const int8_t* w0, float s0,
                                                             const int8_t* w1, float s1,
                                                             const int8_t* qx, float x_scale,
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

__attribute__((target("dotprod"))) float dot_q4_g32_row_dotprod(const uint8_t* w_row,
                                                                const QMatrix& mat, size_t base,
                                                                const int8_t* qx, float x_scale,
                                                                uint32_t cols) {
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

#if defined(SYLM_RUNTIME_I8MM)
bool cpu_has_i8mm() {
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

float quantize_act(const float* x, int8_t* qx, uint32_t n) {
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

float dot_q8_row(const int8_t* w_row, float w_scale, const int8_t* qx, float x_scale,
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
float dot_q4_g32_row(const uint8_t* w_row, const QMatrix& mat, size_t base, const int8_t* qx,
                     float x_scale, const float* x_fp32, uint32_t cols) {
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

void matvec_q_prequant(const QMatrix& mat, const float* x, const int8_t* qx, float x_scale,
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

float matvec_q(const QMatrix& mat, const float* x, int8_t* qx_scratch, float* out) {
  float x_scale = 1.0f;
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON) || defined(__AVX2__)
  x_scale = quantize_act(x, qx_scratch, mat.cols);
#endif
  matvec_q_prequant(mat, x, qx_scratch, x_scale, out);
  return x_scale;
}

#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
void pack_activations_i8mm(const int8_t* qx_all, uint32_t N, uint32_t C, int8_t* xpack) {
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

// ARMv8.6-A I8MM (SMMLA) batched Q4_G32 GEMM over row slice [r_begin, r_end).
// Each vmmlaq_s32 executes 32 INT8 MACs with zero horizontal reduction overhead.
template <bool Causal>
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
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_high_s8(w0_lo), vget_high_s8(w1_lo)),
                         vld1q_s8(xp0 + 16));
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_low_s8(w0_hi), vget_low_s8(w1_hi)),
                         vld1q_s8(xp0 + 32));
        a01 = vmmlaq_s32(a01, vcombine_s8(vget_high_s8(w0_hi), vget_high_s8(w1_hi)),
                         vld1q_s8(xp0 + 48));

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

template <bool Causal>
void matmul_q4_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                    const int8_t* xpack, const float* xs_all, uint32_t N, float* out_all) {
  const uint32_t R = mat.rows;
  const uint64_t work = static_cast<uint64_t>(N) * R * mat.cols;
  if (work >= kParallelQ4Work && R >= 128) {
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

template <bool Causal>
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
  const uint32_t wide_end = r_begin + (r_end - r_begin) / 8 * 8;
  const uint32_t wide_pairs = n_pairs / 4 * 4;
  for (uint32_t first = r_begin; first < wide_end && wide_pairs; first += 8) {
    const int8_t* base = idata + static_cast<size_t>(first) * C;
    for (uint32_t pair = 0; pair < wide_pairs; pair += 4) {
      const int8_t* input = xpack + static_cast<size_t>(pair) * 2 * C;
      int32x4_t sums[4][4] = {};
      for (uint32_t k = 0; k < n_blocks; ++k) {
        const auto* sample = input + k * 16;
        int8x16_t a = vld1q_s8(sample);
        int8x16_t b = vld1q_s8(sample + 2 * C);
        int8x16_t c = vld1q_s8(sample + 4 * C);
        int8x16_t d = vld1q_s8(sample + 6 * C);
        for (uint32_t i = 0; i < 4; ++i) {
          const auto* row = base + 2 * i * C + k * 8;
          int8x16_t w = vcombine_s8(vld1_s8(row), vld1_s8(row + C));
          sums[i][0] = vmmlaq_s32(sums[i][0], w, a);
          sums[i][1] = vmmlaq_s32(sums[i][1], w, b);
          sums[i][2] = vmmlaq_s32(sums[i][2], w, c);
          sums[i][3] = vmmlaq_s32(sums[i][3], w, d);
        }
      }
      for (uint32_t i = 0; i < 4; i += 2) {
        const auto ws = vld1q_f32(mat.scales + first + 2 * i);
        const auto w01 = vzip1q_f32(ws, ws), w23 = vzip2q_f32(ws, ws);
        for (uint32_t j = 0; j < 4; ++j) {
          uint32_t frame = 2 * (pair + j);
          auto xs = vld1_f32(xs_all + frame);
          auto v01 = scale_int8_tile<Causal>(sums[i][j], w01, xs);
          auto v23 = scale_int8_tile<Causal>(sums[i + 1][j], w23, xs);
          float* dest = out_all + static_cast<size_t>(frame) * R + first + 2 * i;
          vst1q_f32(dest, vuzp1q_f32(v01, v23));
          vst1q_f32(dest + R, vuzp2q_f32(v01, v23));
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

template <bool Causal>
void matmul_q8_i8mm(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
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

template void matmul_q4_i8mm_range<false>(const QMatrix&, const float*, const int8_t*,
                                          const int8_t*, const float*, uint32_t, uint32_t, uint32_t,
                                          float*);
template void matmul_q4_i8mm_range<true>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                         const float*, uint32_t, uint32_t, uint32_t, float*);
template void matmul_q4_i8mm<false>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                    const float*, uint32_t, float*);
template void matmul_q4_i8mm<true>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                   const float*, uint32_t, float*);
template void matmul_q8_i8mm_range<false>(const QMatrix&, const float*, const int8_t*,
                                          const int8_t*, const float*, uint32_t, uint32_t, uint32_t,
                                          float*);
template void matmul_q8_i8mm_range<true>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                         const float*, uint32_t, uint32_t, uint32_t, float*);
template void matmul_q8_i8mm<false>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                    const float*, uint32_t, float*);
template void matmul_q8_i8mm<true>(const QMatrix&, const float*, const int8_t*, const int8_t*,
                                   const float*, uint32_t, float*);
#endif

// Batched GEMM over N pre-quantized input rows: uses ARMv8.6-A I8MM SMMLA (2x4 tiles) when
// available, otherwise unpacks each Q4 weight row ONCE into L1 and runs 4-wide NEON dotprod.
void quantize_batch(const float* x_all, uint32_t N, uint32_t cols, int8_t* qx_all, float* xs_all,
                    int8_t* xpack_i8mm) {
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
  (void)cols;
  (void)qx_all;
  (void)xpack_i8mm;
  for (uint32_t b = 0; b < N; ++b) xs_all[b] = 1.0f;
#endif
}

#if defined(__ARM_FEATURE_DOTPROD) || defined(SYLM_RUNTIME_DOTPROD)
void matmul_q4_dotprod_fallback_range(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                                      const float* xs_all, uint32_t N, uint32_t r_begin,
                                      uint32_t r_end, float* out_all) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
  const uint32_t n_groups = C / 32;
  const size_t row_bytes = C / 2;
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
        int32x4_t a0 =
            vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q0 + off)), w_hi, vld1q_s8(q0 + off + 16));
        int32x4_t a1 =
            vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q1 + off)), w_hi, vld1q_s8(q1 + off + 16));
        int32x4_t a2 =
            vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q2 + off)), w_hi, vld1q_s8(q2 + off + 16));
        int32x4_t a3 =
            vdotq_s32(vdotq_s32(zero, w_lo, vld1q_s8(q3 + off)), w_hi, vld1q_s8(q3 + off + 16));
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
      (void)x_all;
      out_all[static_cast<size_t>(b) * R + r] =
          dot_q4_g32_row_dotprod(w_row, mat, base, qb, xs_all[b], C);
#else
      out_all[static_cast<size_t>(b) * R + r] =
          dot_q4_g32_row(w_row, mat, base, qb, xs_all[b], x_all + static_cast<size_t>(b) * C, C);
#endif
    }
  }
}
#endif

void matmul_q_batch_prequant(const QMatrix& mat, const float* x_all, const int8_t* qx_all,
                             const float* xs_all, uint32_t N, float* out_all,
                             const int8_t* xpack_i8mm) {
  const uint32_t R = mat.rows;
  const uint32_t C = mat.cols;
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(SYLM_RUNTIME_I8MM)
  if (xpack_i8mm && N >= 2 && C <= kMaxBatchedCols && (C % 8) == 0 && cpu_has_i8mm()) {
    if (mat.is_int4) {
      matmul_q4_i8mm<false>(mat, x_all, qx_all, xpack_i8mm, xs_all, N, out_all);
    } else {
      matmul_q8_i8mm<false>(mat, x_all, qx_all, xpack_i8mm, xs_all, N, out_all);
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
      bool can_fast_dp = (N >= 4 && C <= kMaxBatchedCols);
#if defined(SYLM_RUNTIME_DOTPROD)
      can_fast_dp = can_fast_dp && use_dp;
#endif
      if (can_fast_dp) {
        matmul_q4_dotprod_fallback_range(mat, x_all, qx_all, xs_all, N, r_begin, r_end, out_all);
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

}  // namespace songyan::quant
