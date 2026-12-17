// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
/** @file Framework-neutral, coherent Linux shared-memory collectives.
 * Bootstrap runs once through the embedding's exchange callback. No foreign
 * virtual addresses cross that boundary. Plans own layouts, not user buffers;
 * a synchronous execute retains access until return. Output regions must be
 * mutually disjoint; input/output aliasing is supported because inputs are
 * published before outputs are materialized. Instances are serialized
 * per communicator, and an error poisons the communicator before storage reuse.
 */
#include "vecops/memory/Model.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <stdexcept>
#include "vecops/runtime/CallAbi.h"
#include "vecops/comm/AllToAll.h"

namespace vecops::memory::model { class MemoryRuntime; class SharedBacking; }
namespace vecops::comm {
class ProgressExecutor;
namespace detail { class CpuAffineCopy; }
enum class Operation : uint32_t { Barrier, Broadcast, AllGather, AllToAll, SumFloat32 };
struct Layout {
  std::vector<int64_t> sizes, strides; // nonnegative element strides
  size_t element_bytes = 1;
};
struct TransferPlan;
struct Specification {
  Operation operation = Operation::Barrier;
  int root = 0;
  uint64_t element_type = 0; // embedding's wire-type identity; zero means opaque bytes
  std::vector<Layout> inputs, outputs;
  // Optional cold plan override, not alias permission. Must match the number
  // of configured levels and agree across ranks. Empty uses platform modes.
  std::vector<int> copy_levels;
  // For materialized AllGather, optionally deliver only to these ranks.
  // All ranks publish their local input. Nonreceivers declare zero outputs.
  std::vector<int> gather_receivers;
  // Optional prepared AllGather DAG. Every rank supplies the same logical
  // plan and the executor validates its supported intermediate bindings.
  std::shared_ptr<const TransferPlan> gather_route;
  // For FP32 SUM, request owner shards and cap the local input publication
  // tasks. Zero selects the replicated reduction. A sharded plan needs a
  // nonempty inter-NUMA-aligned shard for each member.
  uint32_t sum_publication_tasks = 0;
  // Borrowed AllGather consumer's full passes over each shard. Zero records
  // an unknown count; by itself a pass count does not grant alias access.
  unsigned gather_read_passes = 0;
};
/** Optional calibrated CPU copy grain for a single copy at or below max_bytes. */
struct SmallCopyChunks {
  size_t max_bytes;
  size_t chunk_bytes;
};
struct Options {
  uint32_t threads = 1;
  // Root payload allocation uses this exact runtime and its shared authority.
  // The pool is an opaque public resource ID; backend NUMA binding belongs to
  // MemoryRuntime. Imported page aliases never incur a second root charge.
  std::shared_ptr<memory::model::MemoryRuntime> memory_runtime;
  std::string payload_pool;
  std::vector<int> locality_groups;
  // Coarse-to-fine nested partitions. A copy level makes one distributed
  // replica/source in each destination partition; share levels reuse the
  // preceding level's storage. Empty levels preserve locality_groups policy.
  std::vector<std::vector<int>> replica_levels;
  std::vector<int> copy_levels; // 0 share, 1 copy; one per replica level
  std::optional<AllToAllCalibration> all_to_all_calibration;
  size_t initial_capacity = 1 << 20; // Minimum for the first non-empty eager publication.
  // Ordinary eager messages use a small pre-mapped rank-owned staging pool.
  // Control-only groups can omit this pool. Explicit preparation also works
  // on a group that did not request the default.
  bool eager_point_to_point = false;
  size_t relay_threshold = 1 << 20;
  size_t chunk_bytes = 256 << 10;
  std::optional<SmallCopyChunks> small_copy;
  uint64_t timeout_ms = 120000;
  bool relay = true;
  // Auto recognizes equal interleaved AllGather outputs and gives complete
  // destination rows to one worker. Other layouts retain the generic path.
  // CPU copies use vec byte transport with cold ISA selection.
  bool row_owned_copy = true;
  /** AllGather may copy its own snapshot before peers arrive, then validate
   * descriptors after the ready acquire. Previous readers must still retire
   * first; no output/remote inbox is written before descriptor validation.
   * This overlaps local publication with peer computation, not background DMA.
   */
  bool early_snapshot = false;
  // Unset selects SDMA from the bound hardware configuration and its default
  // threshold. Zero disables it. Positive values select an explicit threshold.
  std::optional<size_t> sdma_min_bytes;
  /** Calibrated minimum bytes per contiguous row. Zero disables strided DMA. */
  std::optional<size_t> sdma_min_strided_run_bytes;
  /** Optional rank-wide progress owner. A dedicated owner must be local to
   * the engine selected by the rank's compute placement. */
  std::shared_ptr<ProgressExecutor> progress;
  // Only offload copies to/from a peer served by another SDMA engine.
  // Keep local publication and local receive copies on the CPU in this mode.
  bool sdma_cross_engine_only = true;
  // Optional placement contract for a controlled run. Under this policy a
  // transfer is eligible only when its sampled endpoint NUMA IDs are listed.
  // Automatic mode may use the backend binding's eligible endpoints. An
  // explicit threshold with no list permits all placements on bound devices.
  std::vector<unsigned> sdma_numa_nodes;
  // Ordered alternatives for dynamically admitted host-local backing when payload_pool
  // has insufficient capacity. Each must be accessible to the host peers
  // and support the preferred pool's logical page geometry.
  std::vector<std::string> payload_fallback_pools;
};
struct Statistics {
  // Logical explicit-copy payload, not read+write traffic or fabric bytes.
  uint64_t calls = 0, plans = 0, capacity_growths = 0, copy_bytes = 0;
  // Subset of copy_bytes processed with row ownership. Consumer kernels and
  // implicit loads are not counted here. SDMA bytes are a subset of copy_bytes.
  uint64_t row_copy_calls = 0, row_copy_bytes = 0;
  uint64_t sdma_batches = 0, sdma_bytes = 0, sdma_fallbacks = 0;
  // Subset completed by a wait node after a separate graph submission.
  uint64_t sdma_deferred_batches = 0, sdma_deferred_bytes = 0;
  // Range copies run on the compute caller's team. These counters exclude
  // ownership publication and other metadata-only owner visits.
  uint64_t range_cpu_waves = 0, range_cpu_jobs = 0, range_cpu_dispatches = 0;
  // Private bytes copied alongside a SHM batch, outside copy_bytes.
  uint64_t range_cpu_direct_bytes = 0;
  uint64_t profile_range_cpu_ns = 0, profile_range_requested_lanes = 0, profile_range_nested = 0;
  uint64_t profile_range_dispatch_ns = 0, profile_range_payload_envelope_ns = 0;
  uint64_t profile_range_dispatch_gap_ns = 0, profile_range_worker_copy_ns = 0;
  std::vector<int> compute_worker_tids;
  uint64_t profile_sdma_size = 0, profile_sdma_affinity = 0, profile_sdma_alignment = 0;
  uint64_t profile_sdma_residency = 0, profile_sdma_cpu_choice = 0, profile_sdma_no_channel = 0;
  uint64_t profile_sdma_busy = 0, profile_sdma_submitted = 0, profile_sdma_probe_ns = 0;
  uint64_t sends = 0, receives = 0, p2p_send_bytes = 0, p2p_receive_bytes = 0;
  uint64_t p2p_staging_slots = 0, p2p_dynamic_allocations = 0;
  uint64_t p2p_prepared_edges = 0, p2p_prepared_sends = 0, p2p_prepared_receives = 0;
  uint64_t p2p_graph_sends = 0, p2p_graph_receives = 0;
  int sdma_device = -1;
};
using Exchange = std::function<std::vector<std::string>(const std::string&)>;
struct Mailbox {
  std::function<void(const std::string&, const std::string&)> publish;
  std::function<std::optional<std::string>(const std::string&)> poll;
  std::function<void(const std::string&)> erase;
};
class Plan;
class ExchangeBuffer;
class CollectiveWorkspace;
struct CollectiveWorkspaceSite {
  std::shared_ptr<Plan> plan;
  uint64_t logical_site = 0;
  std::vector<memory::model::BackingRange> ranges;
  bool retire_before_reuse = false;
};
struct PointToPointEdge {
  int source, destination, tag;
  size_t bytes;
  uint64_t type;
  bool operator==(const PointToPointEdge&) const = default;
};
struct PointToPointRequest {
  /** Advance this request on the calling compute thread without blocking. */
  std::function<bool()> test;
  /** Cooperatively progress until the source is reusable or output is ready. */
  std::function<void()> wait;
};
// Collectively rejected capacity admission. Other preparation failures retain
// their phase/rank and must not be treated as a copy fallback.
class ExchangeCapacityError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
enum class PagePlacement : uint32_t { Source, Destination };
enum class PageExchangeKind : uint32_t { AllToAll, AllGather };
struct PageExchangeLayout {
  /** A dense block may be distributed as equal, page-aligned stripes.
   * Interleaved windows order each stripe by peer before the next stripe.
   * Zero stripe_bytes selects the ordinary page-padded peer-major layout.
   */
  size_t stripe_bytes = 0;
  bool interleaved_producer = false;
  bool interleaved_consumer = false;
};
struct LocalTransfer;
class LocalTransferSchedule;
struct RankLocalTransfers;

class Communicator : public std::enable_shared_from_this<Communicator> {
public:
  /** All participants must call exchange in the same bootstrap order. */
  static std::shared_ptr<Communicator> create(int rank, int size, Options options,
      Exchange exchange, const VecopsThreadPoolV1* executor = nullptr, Mailbox mailbox = {});
  ~Communicator();
  enum class CollectiveBacking { eager, deferred, graph };
  /** A deferred plan registers demand without growing backing, even before
   * the first invocation. The cold provisioner must close its capacity before
   * a sealed execution. */
  std::shared_ptr<Plan> prepare(Specification specification,
                                CollectiveBacking backing = CollectiveBacking::eager);
  /** Collectively provision the maximum publication size and the maximum
   * relayed payload for each registered source, rounded to the backing page
   * size. The embedding first stops submissions and drains its local queue.
   * All ranks must enter in the same cold order,
   * with the same completed invocation epoch. A control Barrier or earlier
   * payload invocation does not disable this preparation phase.
   *
   * No publication/borrowed consumer may remain active. The protocol proves
   * all previous readers stopped, removes every imported publication alias,
   * and only then retires/rebuilds roots. Existing publication contents and
   * borrowed addresses are invalidated; user input/output tensors are not.
   * Rebuilt publication capacity is rounded to a mapping page and retains
   * at least the previous capacity.
   * New descriptors are published and all peer mappings acknowledged before
   * return. With growth allowed, returns the SAME bool on every rank: true if
   * any rank allocated publication/relay roots. With growth disabled, returns
   * true before changing backing or aliases when any rank needs to grow.
   * False means the registered capacity and peer mappings are ready.
   * Failures poison the communicator and retain unproven owners as usual.
   * No exchange, allocation or remapping is added to unchanged hot replay.
   */
  bool provision_registered_capacity(bool allow_growth = true);
  /** Cold-bind graph-owned workspace slices in graph site order. All peers
   * agree on geometry and import aliases before execution. This leaves the
   * independent eager publication unchanged. */
  std::shared_ptr<CollectiveWorkspace> bind_graph_workspace(
      const std::vector<CollectiveWorkspaceSite>&);
  /** Cold all-rank AND of a local planning/admission result, using only the
   * metadata exchange. Call in the same order after stopping local submissions
   * and draining work. False is a normal consensus result, not an abort. This
   * does not allocate/map payloads, advance invocation epochs, or run a data
   * collective. Exchange failure or inconsistent call order poisons the group.
   */
  bool preparation_consensus(bool local_success);
  /** Also verify the logical cold stage. Different stage signatures vote false
   * without poisoning the group, after all receipts for this epoch arrive. */
  bool preparation_consensus(bool local_success, uint64_t signature);
  /** Collectively create fixed page aliases outside capture/replay. Producers
   * write peer-major blocks for AllToAll or one source-owned block for
   * AllGather. Consumers see source-major blocks at stable VAs.
   * Blocks are page padded, so callers must honor block_stride(). No payload
   * copy or mmap occurs in begin/publish/retire. Explicit producer/consumer
   * lifetime and read-only consumption are required; this is not a c10d output.
   * A supplied workspace belongs to a graph. The graph orders the first
   * write after the previous last-reader fence. Publish then needs no begin,
   * and retire is a collective last-reader fence unless the graph provides
   * an equivalent rendezvous. These ranges are never communicator staging.
   */
  std::shared_ptr<ExchangeBuffer> prepare_exchange(size_t block_bytes,
      uint32_t slots = 1, PagePlacement placement = PagePlacement::Destination,
      PageExchangeKind kind = PageExchangeKind::AllToAll, PageExchangeLayout layout = {},
      memory::model::BackingRange workspace = {});
  Statistics statistics() const;
  /** Account for a completed staged collective run by an embedding. */
  void record_collective_copies(uint64_t bytes);
  /** Collectively replace the pre-mapped rank-local staging for tagged sends.
   * Peers may reserve different bounds. Pass zero slots on ranks that only
   * receive. A successful call fixes the send bound until the next cold
   * preparation. Slots stay occupied independently of send completion until
   * the receiver copies and retires the payload.
   */
  void prepare_point_to_point(size_t max_payload_bytes, uint32_t slots);
  /** Pair fixed-size tagged endpoints and map each snapshot before execution.
   * All ranks pass the same ordered edges. Each edge admits one outstanding
   * send and receive; use different tags for concurrently live generations.
   * Unlisted tags retain the ordinary point-to-point behavior. With graph
   * payloads enabled, receiver graphs additionally bind a read-only mapping. */
  void prepare_point_to_point_edges(const std::vector<PointToPointEdge>& edges,
                                    bool graph_payloads = false);
  enum class PointToPointPhase { acquire, send, send_wait, recv, recv_ready, recv_retire };
  // Bound cold. Access to data is restricted to the compiler-validated lease
  // between acquire/send or recv_ready/recv_retire, respectively.
  struct PointToPointBinding { void* data; uint64_t generation; };
  PointToPointBinding bind_point_to_point(int peer, int tag, bool sending,
                                         size_t bytes, uint64_t type);
  void point_to_point_phase(int peer, int tag, bool sending, PointToPointBinding binding,
                            PointToPointPhase phase);
  /** Snapshot data and publish a tagged send before returning.
   * If a bounded slot is busy, the caller can advance posted receives while
   * waiting for credit. The staging lease ends after receiver retirement.
   * Receives may copy during caller-side progress, and their result is readable
   * only after completion. Repeated peer/tag pairs match in submission order.
   * The embedding retains buffers until completion and completes pending work
   * before close. Abandoning incomplete work aborts the communicator. A live
   * published backing remains owned until retirement or the stopped handshake.
   */
  PointToPointRequest send(int peer, int tag, const void* data, size_t bytes, uint64_t type);
  PointToPointRequest recv(int peer, int tag, void* data, size_t bytes, uint64_t type);
  PointToPointRequest send(int peer, int tag, const void* data, const Layout&, uint64_t type);
  PointToPointRequest recv(int peer, int tag, void* data, const Layout&, uint64_t type);
  /** Bind reusable storage and receipts for independent local transfer
   * ranges. The descriptors are collective and expressed in local ranks. */
  std::shared_ptr<LocalTransferSchedule> prepare_local_transfers(
      const std::vector<LocalTransfer>& transfers);
  RankLocalTransfers prepare_rank_local_transfers(const std::vector<LocalTransfer>& incident);
  /** Freeze capacity and plan registration after explicit model preparation.
   * Existing prepared plans remain reusable with new buffer addresses. */
  void seal();
  /** Collective cold shutdown after the embedding stops every local reader.
   * Releases roots only after every rank certifies that it has stopped.
   * Abort poisons data operations but does not replace this stopped handshake;
   * peers may collectively close an idle aborted communicator. A missing peer
   * or active exchange lease prevents refund and retains roots conservatively.
   * Closing ends PageExchange access permission and removes its page aliases;
   * producer/consumer tensors must not be used after process-group shutdown.
   */
  void close();
  /** Report a terminal failure to close. Wake peers without certifying
   * stopped or releasing unproven roots. Never use for a recoverable abort. */
  void abandon_close() noexcept;
  void abort() noexcept;
  int rank() const noexcept;
  int size() const noexcept;
private:
  struct State;
  std::unique_ptr<State> state_;
  explicit Communicator(std::unique_ptr<State>);
  PointToPointRequest eager_message(int peer,int tag,const void* source,void* destination,
                                    size_t bytes,uint64_t type,bool sending,
                                    std::shared_ptr<const detail::CpuAffineCopy> copy={});
  friend class Plan;
  friend class ExchangeBuffer;
  friend class CollectiveWorkspace;
  friend class LocalTransferSchedule;
  std::shared_ptr<LocalTransferSchedule> prepare_local_transfers_locked(
      const std::vector<LocalTransfer>& transfers,bool agreed);
};
class CollectiveWorkspace {
public:
  ~CollectiveWorkspace();
  /** Drop local aliases after submissions stop. Retain physical owners until
   * the retirement service observes that every peer unmapped its aliases. */
  void close();
private:
  struct State;
  std::unique_ptr<State> state_;
  explicit CollectiveWorkspace(std::unique_ptr<State>);
  friend class Communicator;
  friend class Plan;
};
class Plan : public std::enable_shared_from_this<Plan> {
public:
  using Consumer = std::function<void(const void* const*, size_t)>;
  ~Plan();
  /** Pointer arrays follow Specification order; no hot allocation or layout
   * construction. Null pointers are valid only for empty layouts. */
  void execute(void* const* outputs, const void* const* inputs);
  /** AllGather into a synchronous read-only lease instead of private outputs.
   * The pointers describe contiguous source snapshots in rank order, with the
   * same byte counts as specification().outputs. The callback must finish all
   * readers before returning, may not retain addresses or reenter this
   * communicator, and may write only separately owned storage. Exceptions
   * poison the communicator. Publication, optional domain replicas and lease
   * retirement are one native graph effect; no full gathered tensor is made.
   */
  void consume(const void* const* inputs, const Consumer& consumer);
  /** Execute on an already resident physical team. Every lane must enter in
   * the same order; idle copy lanes still join dependencies. Lane zero owns
   * protocol publication/polling while other lanes wait locally. No nested
   * pool submission occurs. A team consumer is invoked on ALL lanes and must
   * join every reader before return; it may use the same team's barriers.
   * Exceptions poison the communicator; the embedding must cancel its team
   * when a lane throws. Arrays/consumer and their owners outlive all lanes.
   * A nonzero logical_site identifies a graph instruction independently of a
   * shared shape/route plan. Every peer must supply the same site for an epoch.
   */
  using TeamConsumer = std::function<void(const void* const*, size_t, const VecopsTeamContextV1&)>;
  void execute_on_team(void* const* outputs, const void* const* inputs,
      const VecopsTeamContextV1& team, const TeamConsumer* consumer = nullptr,
      uint64_t logical_site = 0, const CollectiveWorkspace* workspace = nullptr,
      size_t workspace_site = 0);
  /** Exact primary and relay requirements for this route, with page envelopes.
   * A pure barrier has no data requirements. */
  std::vector<size_t> workspace_sizes() const;
  /** The retained provider and maximum width used by this plan. */
  const VecopsThreadPoolV1* thread_pool() const noexcept;
  uint32_t workers() const noexcept;
  const Specification& specification() const noexcept;
private:
  struct State;
  std::unique_ptr<State> state_;
  explicit Plan(std::unique_ptr<State>);
  [[gnu::visibility("hidden")]]
  void execute_impl(void* const*, const void* const*, const Consumer*,
      const VecopsTeamContextV1* = nullptr, const TeamConsumer* = nullptr, uint64_t logical_site = 0,
      const CollectiveWorkspace* = nullptr, size_t workspace_site = 0);
  friend class Communicator;
};
class ExchangeBuffer {
public:
  ~ExchangeBuffer();
  /** One-copy packed AllToAll with a shared destination. Opens and publishes
   * the slot. Keep the lease until the last reader has finished, then retire.
   * Every resident lane must enter with the same packed input and site. */
  void push_packed_on_team(uint32_t slot, const void* input, uint64_t logical_site,
                           const VecopsTeamContextV1& team);
  /** One-copy packed AllToAll with a shared source. The producer has begun
   * the slot and written its shared input. Publishes, copies and retires.
   * Every resident lane must enter with the same packed output. */
  void pull_packed_on_team(uint32_t slot, void* output, const VecopsTeamContextV1& team);
  size_t block_stride() const noexcept;
  size_t block_bytes() const noexcept;
  uint32_t slots() const noexcept;
  /** Prepared upper bound on copy lanes. A short copy or wave may use fewer. */
  uint32_t packed_copy_lanes() const noexcept;
  /** Number of prepared peer waves. Zero means one full-fanout copy phase. */
  size_t packed_push_waves() const noexcept;
  void* producer(uint32_t slot) const;
  const void* consumer(uint32_t slot) const;
  /** begin waits for every previous reader of this slot. publish releases
   * producer writes and acquires every peer's publication. retire follows the
   * last consumer, including asynchronous/native worker reads. A slot follows
   * begin -> producer writes -> publish -> read-only consumers -> retire.
   * Different slots may remain live together; no unbounded version creation.
   * Distinct slots have independent phase locks; a wait on one slot cannot
   * prevent retirement of another. Same-slot phase calls remain serialized.
   * A nonzero logical_site identifies a compiled collective. Publish verifies
   * the corresponding peer sites before allowing any consumer access.
   * Protocol misuse or timeout poisons the buffer; abort wakes peer waiters.
   */
  void begin(uint32_t slot, uint64_t logical_site=0);
  void publish(uint32_t slot);
  void retire(uint32_t slot);
  /** Cold all-participant stopped handshake, including after abort. Active
   * producer/consumer leases must first be retired; no further phase calls are
   * legal after close. A missing stopped acknowledgement remains a failure.
   */
  void close();
  void abort() noexcept;
private:
  void copy_packed_on_team(uint32_t slot, const void* input, void* output, uint64_t logical_site,
                           const VecopsTeamContextV1& team);
  struct State;
  std::unique_ptr<State> state_;
  explicit ExchangeBuffer(std::unique_ptr<State>);
  friend class Communicator;
};
} // namespace vecops::comm
