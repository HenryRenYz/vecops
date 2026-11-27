// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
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
struct MpiNodeGroup;

/** A reusable, prepared group of messages. Its progress engine outlives it.
 * Buffers and the batch stay alive
 * until completion. Send buffers are immutable and receive buffers unavailable
 * to the caller while the batch is in flight. After completion, the caller
 * must also retire any receive readers before resubmitting the batch.
 */
class MpiBatch {
public:
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool receive_ready() const noexcept;
  void wait() const noexcept;

private:
  friend class MpiProgress;
  MpiBatch(const MpiProgress* owner, std::span<const MpiTransfer> transfers);

  const MpiProgress* owner_;
  std::vector<MpiTransfer> transfers_;
  size_t receive_count_ = 0;
  std::atomic<bool> ready_{true};
  std::atomic<bool> receive_ready_{true};
  size_t remaining_ = 0;
  size_t receive_remaining_ = 0;
};

/** Bounded nonblocking point-to-point engine for one MPI caller and one
 * submitter. Construction, progress and destruction belong to the same thread
 * that initialized MPI. Bind that thread before initializing MPI. The caller
 * presents operations in matching per-peer/tag order and drives progress until
 * all batches finish. No MPI calls are made on the submitter's thread.
 * A window must fit all operations in a matching wave. In particular, a
 * receive needed by an in-flight send cannot be queued behind a full window.
 *
 * The public constructor is collective on MPI_COMM_WORLD and creates a private
 * context. Use for_node_leaders() for a host-only transport. Collective
 * constructors must be called in the same order on all participants. Errors on
 * an active MPI context abort the job, since abandoning active requests would
 * allow their buffers to be reused before the transport has finished with them.
 */
class MpiProgress {
public:
  MpiProgress(size_t max_batches, size_t max_requests);
  ~MpiProgress();
  MpiProgress(const MpiProgress&) = delete;
  MpiProgress& operator=(const MpiProgress&) = delete;

  [[nodiscard]] int rank() const noexcept;
  [[nodiscard]] int size() const noexcept;
  [[nodiscard]] int tag_upper_bound() const noexcept;

  /** Collectively discover hosts by Linux boot ID and create a transport
   * among their leaders. Call on the MPI owner on every world rank. */
  [[nodiscard]] static MpiNodeGroup for_node_leaders(size_t max_batches, size_t max_requests);

  /** Prepare and validate a fixed-size batch outside the submission loop.
   * Use multiple bounded batches for a larger transfer. */
  [[nodiscard]] std::unique_ptr<MpiBatch> prepare(std::span<const MpiTransfer> transfers) const;
  /** Submit from the producer thread. False means the queue is full, the
   * batch is still in flight, or it belongs to another engine. */
  [[nodiscard]] bool try_submit(MpiBatch& batch) noexcept;
  /** Poll and dispatch on the MPI owner. True indicates useful progress. */
  bool progress() noexcept;

private:
  friend class MpiBatch;
  friend class MpiSharedPlan;
  void wait(const MpiBatch& batch) const noexcept;
  bool try_start_on_owner(MpiBatch& batch) noexcept;
  void post(MpiBatch& batch) noexcept;
  struct State;
  explicit MpiProgress(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
};

struct MpiNodeGroup {
  int world_rank;
  int local_rank;
  int local_size;
  /** Indexed by world rank. Values are ranks in the leaders' communicator. */
  std::vector<int> rank_agents;
  /** Indexed by agent. Each leader is the lowest world rank in its domain. */
  std::vector<int> leader_world_ranks;
  /** Set on domain leaders only, and only if there is a remote domain. */
  std::unique_ptr<MpiProgress> progress;
};

} // namespace vecops::comm
