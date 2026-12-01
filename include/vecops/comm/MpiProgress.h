// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "vecops/comm/Progress.h"

#include <atomic>
#include <chrono>
#include <cstddef>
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

enum class MpiOperation { barrier, broadcast, scatter, all_gather, all_gather_v, all_to_all, all_to_all_v, all_reduce };
enum class MpiElement { byte, u8, i8, i16, i32, i64, f32, f64 };
enum class MpiReduction { sum, product, minimum, maximum };

/** Contiguous operands with counts and displacements in elements. Broadcast
 * uses its destination in place. AllReduce may use identical source and
 * destination. The other operations use disjoint source and destination.
 * all_to_all has a single count per peer, agreed by the entire communicator.
 */
struct MpiCollective {
  MpiOperation operation;
  MpiElement element = MpiElement::byte;
  MpiReduction reduction = MpiReduction::sum;
  const void* source = nullptr;
  void* destination = nullptr;
  int count = 0;
  int root = 0;
  std::vector<int> send_counts, send_offsets;
  std::vector<int> receive_counts, receive_offsets;
};

class MpiProgress;
class MpiRelay;
struct MpiNodeGroup;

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
 * submitter. In standalone mode the MPI initialization thread owns progress.
 * An executor can own progress instead after MPI initializes. A dedicated
 * executor requires at least MPI_THREAD_SERIALIZED and exclusive use of MPI
 * while it is advancing requests. The caller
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
class MpiProgress : public ProgressSource {
public:
  MpiProgress(size_t max_batches, size_t max_requests);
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

  /** Collectively discover hosts by Linux boot ID and create a transport
   * among their leaders. Call on the MPI owner on every world rank. */
  [[nodiscard]] static MpiNodeGroup for_node_leaders(size_t max_batches, size_t max_requests);

  /** Prepare and validate a fixed-size batch outside the submission loop.
   * Use multiple bounded batches for a larger transfer. */
  [[nodiscard]] std::unique_ptr<MpiBatch> prepare(std::span<const MpiTransfer> transfers) const;
  /** Prepare counts and geometry before replay. Start collectives in the
   * same order on each member of this communicator.
   */
  [[nodiscard]] std::unique_ptr<MpiBatch> prepare(MpiCollective collective) const;
  /** Prepare a bounded broadcast on a matching context dedicated to this
   * protocol. All participants give the same domain ID per group rank and
   * submit broadcasts in identical order. The output aliases the payload.
   */
  [[nodiscard]] std::unique_ptr<MpiBatch> prepare_relay_broadcast(
      std::span<std::byte> payload, int root, std::span<const int> domains,
      std::size_t segment_bytes, std::size_t window) const;
  /** Submit from the producer thread. False means the queue is full, the
   * batch is still in flight, or it belongs to another engine. */
  [[nodiscard]] bool try_submit(MpiBatch& batch) noexcept;
  /** Submit a ready batch, applying backpressure if its ingress is saturated.
   * A caller-driven executor performs one bounded progress visit immediately.
   */
  void submit(MpiBatch& batch);
  /** Poll and dispatch on the MPI owner. True indicates useful progress. */
  bool progress() noexcept;
  ProgressResult advance(std::size_t submit_budget) noexcept override;
  [[noreturn]] void abort();

private:
  friend class MpiBatch;
  friend class MpiSharedPlan;
  void wait(const MpiBatch& batch) const noexcept;
  bool wait_until(const MpiBatch& batch, std::chrono::steady_clock::time_point deadline) const noexcept;
  bool try_start_on_owner(MpiBatch& batch) noexcept;
  bool complete_request(MpiBatch& batch, bool receive) noexcept;
  void post(MpiBatch& batch) noexcept;
  void attach(ProgressExecutor&);
  struct State;
  explicit MpiProgress(std::unique_ptr<State> state);
  std::unique_ptr<State> state_;
  ProgressExecutor* executor_ = nullptr;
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
