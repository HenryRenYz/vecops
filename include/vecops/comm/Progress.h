// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace vecops::comm {

struct ProgressResult {
  bool progressed = false;
  bool pending = false;
};

/** An owner-driven transport. Each visit is nonblocking and can start up to
 * the given number of requests. A prepared wave may exceed the budget only
 * when its matching protocol requires an indivisible start. Return pending
 * while work needs further visits without a new submission notification.
 */
class ProgressSource {
public:
  virtual ~ProgressSource() = default;
  virtual ProgressResult advance(std::size_t submit_budget) noexcept = 0;
};

/** Progress for one rank. Without a CPU, the creating thread owns progress.
 * With a CPU, the pinned owner runs the same visits and idles when eager work
 * is drained. During replay the owner continues to spin, scanning idle
 * transports only after a notification. Producers notify after publishing
 * work to their transport. Registration, control calls and external handoff
 * are cold operations.
 */
class ProgressExecutor {
public:
  struct Options {
    int cpu = -1;
    std::size_t submit_budget = 64;
    unsigned idle_spins = 256;
  };

  explicit ProgressExecutor(Options options);
  ~ProgressExecutor();
  ProgressExecutor(const ProgressExecutor&) = delete;
  ProgressExecutor& operator=(const ProgressExecutor&) = delete;

  bool dedicated() const noexcept;
  bool on_owner() const noexcept;
  std::size_t submit_budget() const noexcept;
  /** Owner-only epoch advanced by successful source visits. Take a snapshot
   * before inspecting dependent readiness so a later source visit stays visible. */
  std::uint64_t source_progress_epoch() const noexcept;

  /** Register a transport on the owner. Deregister it after stopping new
   * submissions and draining its requests, before destroying the transport.
   */
  void attach(ProgressSource&);
  void detach(ProgressSource&);
  void notify() noexcept;
  ProgressResult progress_once();
  /** Kernel boundary on a caller-driven executor. The active transports have
   * already received a visit at submission. The idle path skips the sources. */
  void poll_between_kernels();

  /** Run setup or cleanup on the transport owner with exception propagation. */
  void on_owner_thread(const std::function<void()>&);

  /** Handoff to an external runtime. The caller has closed admission and
   * resolved all dependencies on external MPI calls before draining. */
  void pause_after_drain();
  void resume();

  /** Balanced notifications for a native graph invocation. */
  void enter_replay() noexcept;
  void leave_replay() noexcept;

  class ReplayScope {
  public:
    explicit ReplayScope(ProgressExecutor&) noexcept;
    ~ReplayScope();
    ReplayScope(const ReplayScope&) = delete;
    ReplayScope& operator=(const ReplayScope&) = delete;
  private:
    ProgressExecutor& executor_;
  };

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace vecops::comm
