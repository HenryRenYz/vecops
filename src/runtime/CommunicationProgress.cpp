// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/Progress.h"
#include "vecops/platform/Isolation.h"
#include "vecops/runtime/detail/AtomicWait.h"
#include "vecops/runtime/detail/ControlSlots.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <future>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace vecops::comm {
namespace {

void relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

void bind_cpu(int cpu) {
#if defined(__linux__)
  const auto count = std::max(std::size_t(cpu) + 1, std::size_t(CPU_SETSIZE));
  const auto bytes = CPU_ALLOC_SIZE(count);
  std::unique_ptr<cpu_set_t, void(*)(cpu_set_t*)> set(CPU_ALLOC(count), [](cpu_set_t* mask) { CPU_FREE(mask); });
  if (!set) throw std::bad_alloc();
  CPU_ZERO_S(bytes, set.get());
  CPU_SET_S(cpu, bytes, set.get());
  const int result = pthread_setaffinity_np(pthread_self(), bytes, set.get());
  if (result) throw std::system_error(result, std::generic_category(), "set communication CPU affinity");
  if (sched_getcpu() != cpu) throw std::runtime_error("communication worker did not reach its assigned CPU");
#else
  (void)cpu;
  throw std::invalid_argument("dedicated communication CPU affinity requires Linux");
#endif
}

} // namespace

struct ProgressExecutor::State {
  struct Control {
    const std::function<void()>& body;
    std::exception_ptr error{};
  };

  explicit State(Options value)
    : options(value), controls(platform::isolation().inter_numa), owner(std::this_thread::get_id()) {
    if (options.cpu < -1 || !options.submit_budget)
      throw std::invalid_argument("invalid communication progress CPU or request budget");
    if (options.cpu == -1) return;
    std::promise<void> initialized;
    auto ready = initialized.get_future();
    worker = std::jthread([this, initialized = std::move(initialized)](std::stop_token stop) mutable {
      try {
        bind_cpu(options.cpu);
        owner = std::this_thread::get_id();
        initialized.set_value();
      } catch (...) {
        initialized.set_exception(std::current_exception());
        return;
      }
      run(stop);
    });
    ready.get();
  }

  ~State() {
    if (worker.joinable()) {
      worker.request_stop();
      notify();
      worker.join();
    }
    if (!sources.empty()) std::terminate();
  }

  auto& epoch() noexcept { return controls.get<0>(); }
  auto& replay() noexcept { return controls.get<1>(); }
  auto& control() noexcept { return controls.get<2>(); }
  auto& control_epoch() noexcept { return controls.get<3>(); }

  void notify() noexcept {
    epoch().fetch_add(1, std::memory_order_release);
    if (options.cpu >= 0) epoch().notify_one();
  }

  ProgressResult visit_sources() noexcept {
    ProgressResult result;
    if (paused || sources.empty()) return result;
    auto index = first;
    for (std::size_t i = 0; i < sources.size(); ++i) {
      const auto status = sources[index]->advance(options.submit_budget);
      if (status.progressed) ++source_progress_epoch;
      result.progressed |= status.progressed;
      result.pending |= status.pending;
      if (++index == sources.size()) index = 0;
    }
    if (++first == sources.size()) first = 0;
    return result;
  }

  void run(std::stop_token stop) noexcept {
    unsigned spins = 0;
    std::uint64_t last_epoch = 0;
    bool pending = false;
    while (!stop.stop_requested()) {
      const auto observed = epoch().load(std::memory_order_acquire);
      if (observed != last_epoch) {
        last_epoch = observed;
        if (control().load(std::memory_order_acquire)) {
          auto* call = control().exchange(nullptr, std::memory_order_acquire);
          try { call->body(); }
          catch (...) { call->error = std::current_exception(); }
          control_epoch().fetch_add(1, std::memory_order_release);
          control_epoch().notify_one();
        }
        // Read the notice before scanning. A submission concurrent with
        // this scan either appears in it or changes the next notice.
        pending = true;
      }
      if (pending) {
        const auto result = visit_sources();
        pending = result.pending;
        if (result.progressed) {
          spins = 0;
          continue;
        }
      }
      if (pending || (!paused && replay().load(std::memory_order_relaxed)) || spins < options.idle_spins) {
        if (spins < options.idle_spins) ++spins;
        relax();
        continue;
      }
      if (!stop.stop_requested()) epoch().wait(observed, std::memory_order_acquire);
      spins = 0;
    }
  }

  Options options;
  runtime::detail::ControlSlots<runtime::detail::AtomicWait64, std::atomic<unsigned>,
                               std::atomic<Control*>, runtime::detail::AtomicWait64> controls;
  std::thread::id owner;
  std::mutex dispatch;
  std::vector<ProgressSource*> sources;
  std::size_t first = 0;
  bool paused = false;
  bool caller_pending = false;
  std::uint64_t caller_epoch = 0;
  std::uint64_t source_progress_epoch = 0;
  std::jthread worker;
};

ProgressExecutor::ProgressExecutor(Options options) : state_(std::make_unique<State>(options)) {}
ProgressExecutor::~ProgressExecutor() = default;

bool ProgressExecutor::dedicated() const noexcept { return state_->options.cpu >= 0; }
bool ProgressExecutor::on_owner() const noexcept { return std::this_thread::get_id() == state_->owner; }
std::size_t ProgressExecutor::submit_budget() const noexcept { return state_->options.submit_budget; }
std::uint64_t ProgressExecutor::source_progress_epoch() const noexcept {
  return state_->source_progress_epoch;
}

void ProgressExecutor::on_owner_thread(const std::function<void()>& body) {
  if (on_owner()) {
    body();
    return;
  }
  if (!dedicated()) throw std::logic_error("caller-driven progress requires the owning thread");
  auto& state = *state_;
  std::lock_guard lock(state.dispatch);
  State::Control call{body};
  const auto observed = state.control_epoch().load(std::memory_order_relaxed);
  state.control().store(&call, std::memory_order_release);
  state.notify();
  state.control_epoch().wait(observed, std::memory_order_acquire);
  if (call.error) std::rethrow_exception(call.error);
}

void ProgressExecutor::attach(ProgressSource& source) {
  on_owner_thread([&] {
    auto& sources = state_->sources;
    if (std::find(sources.begin(), sources.end(), &source) != sources.end())
      throw std::invalid_argument("communication source is already registered");
    sources.push_back(&source);
  });
}

void ProgressExecutor::detach(ProgressSource& source) {
  on_owner_thread([&] {
    auto& sources = state_->sources;
    const auto position = std::find(sources.begin(), sources.end(), &source);
    if (position == sources.end()) throw std::invalid_argument("communication source is not registered");
    sources.erase(position);
    if (state_->first >= sources.size()) state_->first = 0;
  });
}

void ProgressExecutor::notify() noexcept { state_->notify(); }

ProgressResult ProgressExecutor::progress_once() {
  if (!on_owner()) throw std::logic_error("only the communication owner may drive progress");
  if (dedicated()) return state_->visit_sources();
  if (state_->paused) return {};
  // A notification arriving during this visit may announce work after its
  // source was sampled. Acknowledge only the epoch captured before visiting.
  const auto observed = state_->epoch().load(std::memory_order_acquire);
  const auto result = state_->visit_sources();
  state_->caller_pending = result.pending;
  state_->caller_epoch = observed;
  return result;
}

void ProgressExecutor::poll_between_kernels() {
  if (!on_owner() || dedicated())
    throw std::logic_error("kernel-boundary progress requires the caller-driven owner");
  if (state_->caller_pending || state_->epoch().load(std::memory_order_acquire) != state_->caller_epoch)
    progress_once();
}

void ProgressExecutor::pause_after_drain() {
  on_owner_thread([&] {
    while (state_->visit_sources().pending) relax();
    state_->paused = true;
  });
}

void ProgressExecutor::resume() { on_owner_thread([&] { state_->paused = false; }); }

void ProgressExecutor::enter_replay() noexcept {
  if (dedicated() && state_->replay().fetch_add(1, std::memory_order_relaxed) == 0) notify();
}

void ProgressExecutor::leave_replay() noexcept {
  if (dedicated()) state_->replay().fetch_sub(1, std::memory_order_relaxed);
}

ProgressExecutor::ReplayScope::ReplayScope(ProgressExecutor& executor) noexcept : executor_(executor) {
  executor_.enter_replay();
}

ProgressExecutor::ReplayScope::~ReplayScope() {
  executor_.leave_replay();
}

} // namespace vecops::comm
