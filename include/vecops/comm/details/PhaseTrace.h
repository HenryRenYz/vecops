// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#include <sys/syscall.h>
#include <unistd.h>

namespace vecops::comm::detail::phase_trace {

enum class Kind { cpu, mpi, sdma, wait };
enum class Clock { unqualified, monotonic, read_failed };

struct Stamp {
  uint64_t generation = 0;
  uint64_t ns = 0;
};

struct Interval {
  // All labels refer to static strings at probe sites.
  const char* site;
  uint64_t begin_ns, end_ns;
  unsigned thread;
  Kind kind;
  bool completed;
};

struct Receipt {
  std::vector<Interval> intervals;
  size_t dropped;
  Clock clock;
};

/** One opt-in process-local observation window. Epoch tokens prevent a late
 * completion from being attributed to a later round. Producers only inspect
 * the generation when inactive. Active capture has bounded storage and is
 * intended for diagnostic runs. */
class Trace {
  static constexpr size_t capacity = 16384;
  inline static std::atomic<uint64_t> active_{0};
  inline static std::mutex mutex_;
  inline static uint64_t sequence_ = 0;
  inline static std::vector<Interval> intervals_;
  inline static size_t dropped_ = 0;
  inline static Clock clock_ = Clock::unqualified;

public:
  static uint64_t now() noexcept {
#if defined(__linux__) && defined(CLOCK_MONOTONIC)
    constexpr uint64_t ns_per_second = 1'000'000'000;
    timespec value{};
    if (::clock_gettime(CLOCK_MONOTONIC, &value) != 0 || value.tv_sec < 0 ||
        value.tv_nsec < 0 || static_cast<uint64_t>(value.tv_nsec) >= ns_per_second)
      return 0;
    const auto sec = static_cast<uint64_t>(value.tv_sec);
    const auto ns = static_cast<uint64_t>(value.tv_nsec);
    if (sec > (std::numeric_limits<uint64_t>::max() - ns) / ns_per_second)
      return 0;
    return sec * ns_per_second + ns;
#else
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
#endif
  }

  static void begin() {
    std::lock_guard lock(mutex_);
    if (active_.load(std::memory_order_relaxed))
      throw std::logic_error("communication phase trace is already active");
    intervals_.clear();
    intervals_.reserve(capacity);
    dropped_ = 0;
#if defined(__linux__) && defined(CLOCK_MONOTONIC)
    clock_ = now() ? Clock::monotonic : Clock::read_failed;
#else
    clock_ = Clock::unqualified;
#endif
    active_.store(++sequence_, std::memory_order_release);
  }

  static Receipt end() {
    std::lock_guard lock(mutex_);
    if (!active_.exchange(0, std::memory_order_acq_rel))
      throw std::logic_error("communication phase trace is not active");
    return {intervals_, dropped_, clock_};
  }

  static Stamp start() noexcept {
    const auto generation = active_.load(std::memory_order_acquire);
    if (!generation) return {};
    const auto ns = now();
    if (!ns) {
      std::lock_guard lock(mutex_);
      if (generation == active_.load(std::memory_order_relaxed)) clock_ = Clock::read_failed;
    }
    return {generation, ns};
  }

  static void record(Stamp stamp, Kind kind, const char* site, bool completed = true,
                     uint64_t end_ns = 0) noexcept {
    if (!stamp.generation || stamp.generation != active_.load(std::memory_order_acquire)) return;
    if (!end_ns) end_ns = now();
    const auto thread = static_cast<unsigned>(::syscall(SYS_gettid));
    std::lock_guard lock(mutex_);
    if (stamp.generation != active_.load(std::memory_order_relaxed)) return;
    if (!stamp.ns || !end_ns || end_ns < stamp.ns) {
      clock_ = Clock::read_failed;
      ++dropped_;
    } else if (intervals_.size() == capacity) {
      ++dropped_;
    } else {
      intervals_.push_back({site, stamp.ns, end_ns, thread, kind, completed});
    }
  }
};

class Scope {
  const Stamp stamp_;
  const Kind kind_;
  const char* const site_;

public:
  Scope(Kind kind, const char* site, bool enabled = true) noexcept
      : stamp_(enabled ? Trace::start() : Stamp{}), kind_(kind), site_(site) {}
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  ~Scope() { Trace::record(stamp_, kind_, site_); }
};

} // namespace vecops::comm::detail::phase_trace
