// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "vecops/comm/Progress.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace vecops::comm {

/** MPI_BYTE message between the calling MPI agent and another agent.
 * Buffer storage remains fixed for the lifetime of the prepared batch.
 * For a send, only source is set. For a receive, only destination is set.
 */
struct MpiTransfer {
  int peer;
  int tag;
  size_t bytes;
  const void* source = nullptr;
  void* destination = nullptr;
};

class MpiProgress;

/** A reusable, prepared group of messages. Its progress engine outlives it.
 * Buffers and the batch stay alive
 * until completion. Send buffers are immutable and receive buffers unavailable
 * to the caller while the batch is in flight. After completion, the caller
 * must also retire any receive readers before resubmitting the batch.
 */
class MpiBatch {
public:
  ~MpiBatch();
  static void operator delete(void* storage) noexcept;
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool receive_ready() const noexcept;
  /** Wait for full completion. Multiple readers may wait concurrently
   * while the engine and batch stay alive and the batch is not resubmitted. */
  void wait() const noexcept;
  [[nodiscard]] bool wait_until(std::chrono::steady_clock::time_point deadline) const noexcept;

private:
  friend class MpiProgress;
  enum class Completion : unsigned char { complete, pending, received };
  struct State;
  explicit MpiBatch(State& state) noexcept : state_(state) {}
  static std::size_t storage_stride();
  template <class Request>
  static std::unique_ptr<MpiBatch> create(const MpiProgress* owner, Request&& request);
  size_t request_count() const noexcept;
  void mark_submitted() noexcept;
  void publish(Completion phase) noexcept;

  // The polling path reads this slot directly while the owner mutates State.
  std::atomic<Completion> completion_{Completion::complete};
  State& state_;
};

/** Bounded nonblocking MPI engine for one MPI caller and one
 * submitter. An executor owns all MPI progress after MPI initializes. A dedicated
 * executor requires at least MPI_THREAD_SERIALIZED and exclusive use of MPI
 * while it is advancing requests. The caller
 * presents operations in matching per-peer/tag order and drives progress until
 * all batches finish. No MPI calls are made on the submitter's thread.
 * A window must fit all operations in a matching wave. In particular, a
 * receive needed by an in-flight send cannot be queued behind a full window.
 *
 * Constructors create a private matching context in the same order on every
 * participant. The adapter checks each endpoint's physical host. Errors on
 * an active MPI context abort the job, since abandoning active requests would
 * allow their buffers to be reused before the transport has finished with them.
 */
class MpiProgress : public ProgressSource {
public:
  struct Profile {
    uint64_t post_calls = 0, post_ns = 0, poll_calls = 0, poll_ns = 0, completions = 0;
  };

  /** Call on the MPI initialization thread. The executor outlives the group. */
  MpiProgress(ProgressExecutor& executor, size_t max_batches, size_t max_requests);
  /** Every member supplies the same order and transport tag. The membership
   * is expressed in MPI_COMM_WORLD ranks. Only members call this overload.
   */
  MpiProgress(ProgressExecutor& executor, std::span<const int> world_members,
              int transport_tag, size_t max_batches, size_t max_requests);
  ~MpiProgress() override;
  MpiProgress(const MpiProgress&) = delete;
  MpiProgress& operator=(const MpiProgress&) = delete;

  [[nodiscard]] int rank() const noexcept;
  [[nodiscard]] int size() const noexcept;
  [[nodiscard]] int tag_upper_bound() const noexcept;
  [[nodiscard]] Profile profile() const noexcept;

  /** Prepare and validate a fixed-size batch outside the submission loop.
   * Use multiple bounded batches for a larger transfer. */
  [[nodiscard]] std::unique_ptr<MpiBatch> prepare(std::span<const MpiTransfer> transfers) const;
  /** Submit from the producer thread. False means the queue is full, the
   * batch is still in flight, or it belongs to another engine. */
  [[nodiscard]] bool try_submit(MpiBatch& batch) noexcept;
  /** Ingress capacity available to the single producer. The owner only
   * frees slots between producer submissions. */
  [[nodiscard]] size_t submission_slots() const noexcept;
  /** Submit a ready prefix in matching order with one publication to the
   * owner. Each batch retains its own completion and request-window credit.
   * Entries outside the admitted prefix remain untouched. */
  [[nodiscard]] size_t try_submit_prefix(std::span<MpiBatch* const> batches) noexcept;
  /** Submit a ready batch, applying backpressure if its ingress is saturated.
   * Only the producer may wait for queue space.
   * A caller-driven executor performs one bounded progress visit immediately.
   */
  void submit(MpiBatch& batch);
  /** Poll and dispatch on the MPI owner. True indicates useful progress. */
  bool progress() noexcept;
  ProgressResult advance(std::size_t submit_budget) noexcept override;
  [[noreturn]] void abort();

private:
  friend class MpiBatch;
  void wait(const MpiBatch& batch) const noexcept;
  bool wait_until(const MpiBatch& batch, std::chrono::steady_clock::time_point deadline) const noexcept;
  bool try_start_on_owner(MpiBatch& batch) noexcept;
  bool complete_request(MpiBatch& batch, bool receive) noexcept;
  void post(MpiBatch& batch) noexcept;
  void attach(ProgressExecutor&);
  struct State;
  std::unique_ptr<State> state_;
  ProgressExecutor* executor_ = nullptr;
};

} // namespace vecops::comm
