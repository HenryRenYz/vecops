// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/MpiSharedPlan.h"

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>

namespace vecops::comm {
static_assert(std::atomic_ref<uint32_t>::is_always_lock_free);

bool MpiSharedSlot::start() noexcept {
  uint32_t phase = Idle;
  return std::atomic_ref(phase_).compare_exchange_strong(phase, Submitted, std::memory_order_acq_rel);
}

bool MpiSharedSlot::ready() const noexcept {
  return std::atomic_ref(phase_).load(std::memory_order_acquire) & Complete;
}

bool MpiSharedSlot::receive_ready() const noexcept {
  return std::atomic_ref(phase_).load(std::memory_order_acquire) & Received;
}

bool MpiSharedSlot::wait_receive_for(std::chrono::nanoseconds timeout) noexcept {
  return wait_until(Received, ReceiveWaiter, timeout);
}

bool MpiSharedSlot::wait_for(std::chrono::nanoseconds timeout) noexcept {
  return wait_until(Complete, CompleteWaiter, timeout);
}

bool MpiSharedSlot::wait_until(uint32_t target, uint32_t waiter,
                              std::chrono::nanoseconds timeout) noexcept {
  using namespace std::chrono;
  using Clock = steady_clock;
  auto phase = std::atomic_ref(phase_);
  if (phase.load(std::memory_order_acquire) & target) return true;
  const auto begin = Clock::now();
  while (true) {
    uint32_t observed = phase.load(std::memory_order_acquire);
    if (observed & target) return true;
    if (observed == Idle) return false;
    const auto elapsed = duration_cast<nanoseconds>(Clock::now() - begin);
    if (elapsed >= timeout) return false;
    const uint32_t expected = observed | waiter;
    if (expected != observed && !phase.compare_exchange_strong(observed, expected, std::memory_order_acq_rel))
      continue;
    const auto remain = timeout - elapsed;
    const auto seconds = duration_cast<std::chrono::seconds>(remain);
    const timespec wait{seconds.count(), (remain - seconds).count()};
    if (syscall(SYS_futex, &phase_, FUTEX_WAIT, expected, &wait, nullptr, 0) < 0 &&
        errno != EINTR && errno != EAGAIN && errno != ETIMEDOUT)
      return false;
  }
}

bool MpiSharedSlot::retire() noexcept {
  auto phase = std::atomic_ref(phase_);
  uint32_t observed = phase.load(std::memory_order_acquire);
  return (observed & Complete) && phase.compare_exchange_strong(observed, Idle, std::memory_order_acq_rel);
}

} // namespace vecops::comm
