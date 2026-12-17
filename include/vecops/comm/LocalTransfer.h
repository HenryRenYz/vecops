// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/ops/ByteTransferAbi.h"
#include "vecops/memory/Model.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vecops::comm {

class Communicator;
enum class LocalTransferMethod;

/** A publication range and one reader of it. Equal publication IDs for the
 * same source describe the same snapshot. The source is the sole writer.
 * backing_owner places its payload in that rank's pool, or in the writer's
 * pool when omitted. All readers of a publication agree on its backing owner.
 * All ranks in the host-local communicator bind the same ordered descriptors. */
struct LocalTransfer {
  int source;
  int destination;
  std::size_t publication;
  std::size_t bytes;
  int backing_owner=-1;
  // Certified pool of a placed publication. Empty allows the normal allocation pool.
  std::string backing_pool;
};

/** Host-local, per-range ready and last-reader receipts for a prepared plan.
 * The compute caller copies or queues the DMA. A communication owner can
 * advance DMA while other transports and dependencies continue to progress. */
class LocalTransferSchedule {
public:
  enum class Step { pending, ready, compute };
  using CopyRange=VecopsByteCopyRangeV1;
  // Sorted (available, measured active) widths for one copy command.
  using CopyLaneBudget = std::vector<std::pair<uint32_t, uint32_t>>;

  class CopyWave {
  public:
    void reserve(std::size_t ranges) { commands_.reserve(ranges); }
    std::size_t size() const noexcept { return commands_.size(); }
    uint32_t active_lanes(uint32_t available) const noexcept;
    void discard() noexcept { commands_.clear(); }
    CopyRange range(std::size_t index) const noexcept {
      const auto& item=commands_[index];
      return {item.destination,item.source,item.bytes};
    }
  private:
    friend class LocalTransferSchedule;
    struct Command {
      void* destination;
      const void* source;
      std::size_t bytes;
      uint64_t* receipt;
      uint64_t generation;
      std::span<const CopyLaneBudget::value_type> budget{};
      bool schedule_backing = true;
    };
    std::vector<Command> commands_;
  };

  class ProducerBindings {
  public:
    ~ProducerBindings();
  private:
    friend class LocalTransferSchedule;
    struct State;
    explicit ProducerBindings(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
  };

  ~LocalTransferSchedule();
  /** Map one graph-owned complete producer range per source. The supplied
   * slots are the same ordered static subset on every rank on this host.
   * Peer mappings are read-only. Their owner may write a new invocation only
   * after all local and transport readers of its prior invocation retired. */
  std::shared_ptr<const ProducerBindings> bind_producers(
      const std::vector<std::size_t>& slots,const memory::model::BackingRange& local,
      void* producer,std::size_t bytes);
  /** Return the producer's candidate pools that every reader on its route
   * is allowed to map and that satisfy the shared-page contract. */
  std::vector<std::string> producer_pools(const std::vector<std::size_t>& slots,
      std::span<const std::string> candidates) const;
  /** Serialize generation/receipt bookkeeping when several prepared
   * invocations use this schedule. Never hold across payload execution. */
  std::unique_lock<std::mutex> lock_generation();
  uint64_t begin(std::shared_ptr<const ProducerBindings> producers = {});
  /** A transport may write directly into this publication's backing when
   * the prior generation's local readers are retired. Call publish only
   * after that transport has finished writing. */
  void* receive_target(std::size_t edge, uint64_t generation, bool hold = true);
  /** A null wave permits only nonblocking owner transitions. A compute step
   * becomes ready after the caller executes its wave. */
  Step publish(std::size_t edge, uint64_t generation, const void* source, CopyWave*);
  /** Queue a copy from a visible shared publication into its ingress output.
   * The writer must have acquired the generation's target with hold=true.
   * Return false while the publication is still pending. */
  bool materialize(std::size_t edge, uint64_t generation, void* destination, CopyWave&);
  /** Prepare for a receiver's final buffer in a certified single pool and a
   * compute executor bound to the schedule's memory scope. */
  CopyLaneBudget prepare_receive_lane_budget(std::size_t edge, const std::string& target_pool) const;
  /** When supplied, the prepared budget and final-buffer binding must outlive the wave. */
  Step receive(std::size_t edge, uint64_t generation, void* destination,
               LocalTransferMethod method, CopyWave*, const CopyLaneBudget* budget = nullptr);
  /** Run the reserved CPU copies on the compute team in one dispatch. The
   * wave retains its receipts until the caller rejoins the readiness lock.
   * Only one reserved wave per schedule may be executing. */
  /** Optional private copies may share an existing parallel CPU dispatch.
   * The caller must hold the operand owners and prove those operands cannot
   * have distinct virtual aliases. The other wave operands must be within
   * those private allocations or the schedule's own shared backing. Returns
   * false without copying if the combined wave cannot run independently. */
  bool copy(const CopyWave&, std::span<const CopyRange> private_copies = {});
  /** Publish readiness and acknowledgments after the successful copy. */
  void commit(CopyWave&) noexcept;
  /** A read-only consumer may borrow the published address until acknowledge. */
  const void* borrow(std::size_t edge, uint64_t generation) const;
  /** Retire a reader; a graph materialization also records its copied bytes. */
  void acknowledge(std::size_t edge, uint64_t generation, bool materialized = false);
  bool retire(uint64_t generation);
  bool cancel_unpublished(uint64_t generation);
  /** Reject new work after a member aborts or stops. */
  void check_running() const;
  /** Join this generation's submitted device work after cancellation. The
   * generation and its shared backing remain retained without reader ACKs. */
  void stop_device_access(uint64_t generation) noexcept;
  void close();
private:
  struct State;
  std::unique_ptr<State> state_;
  explicit LocalTransferSchedule(std::unique_ptr<State>);
  friend class Communicator;
};

/** Slot numbers in the same order as the caller's incident descriptors. */
struct RankLocalTransfers {
  std::shared_ptr<LocalTransferSchedule> schedule;
  std::vector<std::size_t> slots;
};

} // namespace vecops::comm
