// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
#include <chrono>
#include <cstdint>

namespace vecops::memory::model {
// Per submitting thread. Stage counters are inclusive, in monotonic ns.
// No global lock and no samples or addresses survive the operation.
struct PreparationMetrics {
  std::uint64_t authorization{}, validation{}, admission_wait{}, encoding{}, cache_claim{};
  std::uint64_t capacity{}, shared_wait{}, sampling{}, placement{};
  static PreparationMetrics& current() {
    static thread_local PreparationMetrics metrics;
    return metrics;
  }
};

class PreparationTimer {
  using Clock = std::chrono::steady_clock;
  std::uint64_t* counter_;
  Clock::time_point started_ = Clock::now();

public:
  explicit PreparationTimer(std::uint64_t& counter) : counter_(&counter) {}
  PreparationTimer(const PreparationTimer&) = delete;
  PreparationTimer& operator=(const PreparationTimer&) = delete;
  void next(std::uint64_t& counter) {
    const auto now = Clock::now();
    *counter_ += std::chrono::duration_cast<std::chrono::nanoseconds>(now - started_).count();
    started_ = now;
    counter_ = &counter;
  }
  ~PreparationTimer() { next(*counter_); }
};
} // namespace vecops::memory::model
