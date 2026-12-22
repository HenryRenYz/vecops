// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once
// Generic resource, placement, allocation and execution contracts.
// Bandwidth is GiB/s; byte fields and planned addresses are exact integers.
#include <any>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <utility>
#include <vector>

namespace vecops::memory::model {
// BEGIN DOCUMENTED TYPES
enum class AccessMode { read, write };
enum class MappingMode { unknown, none, direct, requires_mapping };
enum class SharingMode { shared, read_write };
enum class DemandKind { read, write, traffic, occupancy };
enum class ResourceKind { bandwidth, execution_slots };
enum class ModelTargetKind { access, method, resource };
using BindingRequests = std::map<std::string, std::string>;
using BackendBindings = std::map<std::string, std::any>;
struct CapacityGroup {
  std::string id;
  std::optional<std::uint64_t> capacity_bytes;
};
struct AllocationDomain {
  std::string id;
  std::string rule;
  std::vector<std::string> members;
};

struct Agent {
  std::string id;
  std::vector<std::string> capabilities;
  std::optional<std::string> address_space;
};

struct MemoryPool {
  std::string id;
  std::optional<std::uint64_t> capacity_bytes;
  std::optional<std::string> address_space;
  std::optional<std::uint64_t> granularity_bytes;
  std::vector<std::uint64_t> page_sizes_bytes;
  std::optional<std::string> read_service;
  std::optional<std::string> write_service;
  std::string capacity_group;
};

struct AccessConnection {
  std::string id;
  std::string rule;
  std::string agent;
  std::string pool;
  std::vector<AccessMode> access;
  std::optional<std::map<std::string, double>> bandwidth;
  std::optional<double> latency_ns;
  MappingMode mapping;
  std::vector<std::string> prerequisites;
  std::optional<std::string> read_service;
  std::optional<std::string> write_service;
  std::vector<std::string> read_fabric;
  std::vector<std::string> write_fabric;
};

struct Resource {
  std::string id;
  std::string rule;
  std::optional<double> bandwidth;
  std::optional<double> read;
  std::optional<double> write;
  SharingMode sharing;
  ResourceKind kind;
  std::optional<std::uint64_t> slots;
};

struct ResourceDemand {
  std::string resource;
  DemandKind service;
  double amount; // traffic: GiB work/GiB payload; occupancy: fixed slot count
  std::uint64_t per_invocation_bytes; // bandwidth demands only, separate from occupancy
};

struct Route {
  std::string id;
  std::optional<std::string> agent;
  std::optional<std::string> controller;
  std::string source;
  std::string target;
  std::vector<ResourceDemand> demands;
};

struct Method {
  std::string id;
  bool request_executor;
  std::optional<double> bandwidth;
  std::optional<double> startup_us;
  std::optional<std::uint64_t> registration_bits;
  std::vector<Route> routes;
};

struct ResourceGraph {
  std::vector<Agent> agents;
  std::vector<MemoryPool> pools;
  std::vector<AccessConnection> access;
  std::vector<Resource> resources;
  std::vector<Method> methods;
  std::vector<AllocationDomain> domains;
  std::vector<CapacityGroup> capacity_groups;
};

struct ModelBinding {
  ModelTargetKind target_kind;
  std::string target;
  std::string profile;
};

struct CalibrationCase {
  std::string method;
  std::string route;
  std::optional<std::string> executor;
  std::string operation;
  std::string profile;
  std::uint64_t sample;
};

struct PerformanceDatabase {
  std::vector<ModelBinding> bindings;
  std::map<std::string, std::map<std::string, std::any>> profiles;
  std::map<std::string, std::map<std::string, std::any>> method_models;
  std::vector<CalibrationCase> cases; // topology predicates already resolved
};
// END DOCUMENTED TYPES

// BEGIN PLANNING TYPES
struct PlacementPlan {
  std::string address_space;
  std::uint64_t stripe_bytes;
  std::map<std::string, std::uint64_t> weights;
  std::vector<std::string> cycle;
  std::uint64_t phase;
};
struct PlacedSegment {
  std::uint64_t offset_bytes;
  std::uint64_t size_bytes;
  std::string pool;
};
struct Activity {
  std::string id;
  std::string method;
  std::optional<std::string> route;
  std::uint64_t payload_bytes;
  std::vector<std::string> dependencies;
  std::vector<ResourceDemand> demands;
  double fixed_us; // non-bandwidth service: compute, registration, synchronization
  std::optional<std::string> executor;
};
struct CostPlan {
  std::vector<Activity> activities;
};
struct PoolBudget {
  std::string capacity_group;
  std::uint64_t system_available_bytes;
  std::uint64_t hard_limit_bytes;
  std::uint64_t committed_bytes;
  std::uint64_t live_bytes;
  std::uint64_t idle_available_bytes;
  std::uint64_t idle_reserved_bytes;
  std::uint64_t retired_bytes;
  std::uint64_t unbacked_reserved_bytes;
  std::uint64_t largest_cached_block_bytes;
  // Shared authority headroom usable by this runtime, including its unused
  // ordinary-page credit. Ownership counters above remain local.
  std::optional<std::uint64_t> shared_remaining_bytes = std::nullopt;
};
struct BudgetConstraint {
  std::string id;
  std::vector<std::string> capacity_groups;
  std::uint64_t remaining_bytes;
};
struct PoolAvailability {
  std::string pool;
  std::string capacity_group;
  std::uint64_t allocatable_bytes;
  std::uint64_t largest_cached_block_bytes;
  std::vector<std::string> shared_constraints;
};
struct BudgetSnapshot {
  std::uint64_t epoch;
  std::vector<PoolBudget> groups;
  std::vector<BudgetConstraint> constraints;
  std::vector<PoolAvailability> pools;
};
struct RuntimeState {
  BudgetSnapshot budgets;
  std::vector<Activity> active;
  std::map<std::string, std::string> registrations;
};
struct ResourceView {
  ResourceGraph graph;
  std::vector<std::string> executable_agents;
  std::vector<std::string> allocatable_pools;
  std::vector<std::string> accessible_pools; // may include import/protocol-only pools
  std::map<std::string, std::uint64_t> execution_slots;
  std::uint64_t epoch;
  std::map<std::string, unsigned> allocation_tiers;
  // A slower allocation tier may still be inside the authorized home socket.
  std::vector<std::string> borrow_pools{};
};
/** private_movable is process-private, whole-root and single-active-VA only.
 * It cannot be exported, sliced, inherited across fork, or mapped concurrently.
 * Same-VA Tensor views remain valid while retaining their mapping owner. */
enum class BackingMode { private_memory, shareable_remappable, private_movable };
struct AllocationInfo {
  std::string id;
  std::string address_space;
  std::uint64_t requested_bytes;
  std::uint64_t mapped_bytes;
  std::uint64_t page_bytes;
  std::vector<std::uint64_t> actual_page_sizes_bytes;
  std::vector<PlacedSegment> segments;
  bool shareable;
  bool remappable;
  std::uint64_t generation;
  BackingMode mode = BackingMode::private_memory;
};
// A key identifies a page pattern and its mapping constraints, excluding length.
struct ResolvedPlacement {
  std::string key;
  std::string address_space;
  std::uint64_t page_bytes;
  std::vector<PlacedSegment> segments;
};
struct VirtualRegion {
  std::string id;
  std::string address_space;
  std::uint64_t bytes;
  std::uint64_t page_bytes;
  /** Minimum absolute VA base alignment, independent of mapping/page geometry.
   * Zero uses page_bytes; otherwise a power of two. Effective alignment is at
   * least page_bytes. Strong alignment changes no physical capacity charge.
   */
  std::uint64_t base_alignment_bytes = 0;
};
struct SharingContract {
  std::string id;
  std::vector<std::string> participants;
  std::vector<std::string> producers;
  std::vector<std::string> consumers;
  std::string protocol; // publish/acquire/retire semantics, not a collective name
};
struct AddressSlot {
  std::string id;
  std::string region;
  std::uint64_t offset_bytes;
  std::uint64_t size_bytes;
  ResolvedPlacement placement;
  std::optional<std::string> sharing_contract;
};
struct AddressLayout {
  std::vector<VirtualRegion> regions;
  std::vector<AddressSlot> slots;
};
struct BackingRequest {
  std::string id; // globally unique within the agreed layout generation
  std::string owner;
  std::string pool;
  std::uint64_t bytes;
  std::uint64_t page_bytes;
  BackingMode mode;
  std::vector<std::string> export_to;
};
struct PageMapping {
  std::string region;
  std::uint64_t virtual_offset_bytes;
  std::string backing;
  std::uint64_t backing_offset_bytes;
  std::uint64_t size_bytes;
  std::vector<AccessMode> access;
};
// Contains no tensor/operator/lifetime concepts. Slots are opaque byte ranges.
struct MemoryRecipe {
  std::string participant;
  std::optional<std::string> layout_id;
  std::uint64_t layout_generation;
  std::vector<SharingContract> sharing_contracts;
  AddressLayout addresses;
  std::vector<BackingRequest> backings;
  std::vector<PageMapping> mappings;
};
struct ParticipantLayout {
  std::string participant;
  AddressLayout addresses;
  std::vector<PageMapping> mappings;
};
struct DistributedLayout {
  std::string id;
  std::uint64_t generation;
  std::vector<SharingContract> sharing_contracts;
  std::vector<BackingRequest> backings;
  std::vector<ParticipantLayout> participants;
};
struct SharedRange {
  std::string backing;
  std::uint64_t offset_bytes;
  std::uint64_t size_bytes;
  std::string sharing_contract;
  std::uint64_t layout_generation;
  std::uint64_t data_epoch;
};
struct TransferEndpoint {
  std::string address_space;
  std::vector<PlacedSegment> segments;
};
struct AccessQuery {
  std::string agent;
  TransferEndpoint memory;
  AccessMode access;
  std::uint64_t payload_bytes;
  std::optional<std::string> method;
};
struct TransferQuery {
  TransferEndpoint source;
  TransferEndpoint target;
  std::string method;
  std::optional<std::string> executor;
  std::uint64_t payload_bytes;
  std::vector<std::string> satisfied_prerequisites;
};
struct TransferCandidate {
  std::string method;
  std::vector<std::string> routes;
  std::vector<std::string> prerequisites;
};
struct CostContext {
  std::uint64_t view_epoch;
  std::vector<Activity> active;
  std::map<std::string, std::uint64_t> execution_slots;
  bool include_preparation;
};
enum class CostQuality { calibrated, interpolated, reference, incomplete };
struct CostEstimate {
  double preparation_us;
  double service_us;
  double completion_us;
  double total_us;
  std::optional<double> lower_us;
  std::optional<double> upper_us;
  CostQuality quality;
  std::vector<ResourceDemand> demands;
  std::vector<std::string> missing_facts;
};
enum class MemoryRefKind { slot, external };
struct ByteRangeRef {
  MemoryRefKind kind;
  std::string memory; // plan symbol in the selected namespace, never an imported-object ID
  std::uint64_t offset_bytes;
  std::uint64_t size_bytes;
};
enum class MemoryOpcode { copy, fill, register_range, unregister_range, fence };
struct MemoryCommand {
  std::string id;
  MemoryOpcode opcode;
  std::optional<ByteRangeRef> source;
  std::optional<ByteRangeRef> target;
  std::uint64_t fill_byte;
  std::string method;
  std::optional<std::string> route;
  std::string queue; // symbolic queue resolved by backend; includes executor binding
  std::vector<std::string> dependencies;
  std::vector<std::string> wait_ports; // symbolic event ports, bound per invocation
};
struct MemoryCommandPlan {
  std::vector<MemoryCommand> commands;
};
struct InvocationStamp {
  std::string id;
  std::uint64_t binding_generation;
};
struct ResolvedMemorySpan {
  std::uint64_t offset_bytes; // relative to the bound symbol
  std::uint64_t size_bytes;
  std::optional<std::string> physical_identity; // canonical backing identity, not a VA
  std::uint64_t physical_offset_bytes;
  std::vector<AccessMode> access;
  std::optional<std::string> pool;
};
struct MemoryDescriptor {
  MemoryRefKind kind;
  std::string symbol;
  std::string address_space;
  std::uint64_t size_bytes;
  std::uint64_t generation;
  std::vector<ResolvedMemorySpan> spans; // sorted, complete, nonoverlapping coverage
};
struct OperandEnvironment {
  std::optional<InvocationStamp> invocation; // null: offline metadata, not submit authority
  std::vector<MemoryDescriptor> memories;
};
// END PLANNING TYPES

// BEGIN API TYPES
struct Error {
  std::string code;
  std::string message;
};
template <class T>
struct Result {
  std::variant<T, Error> state;
  explicit operator bool() const {
    return std::holds_alternative<T>(state);
  }
  T& value() & {
    return std::get<T>(state);
  }
  T value() && {
    return std::get<T>(std::move(state));
  }
};
template <>
struct Result<void> {
  std::optional<Error> error;
  explicit operator bool() const {
    return !error;
  }
};

struct Scope {
  // IDs selected by discovery after affinity / cpuset.mems / device grants.
  std::vector<std::string> executable_agents;
  std::vector<std::string> allocatable_pools;
  std::vector<std::string> accessible_pools; // may include import/protocol-only pools
  std::map<std::string, std::uint64_t> execution_slots;
  std::map<std::string, unsigned> allocation_tiers;
  // A slower allocation tier may still be inside the authorized home socket.
  std::vector<std::string> borrow_pools{};
};
struct BackendDescriptor {
  std::string object;
  std::string backend;
  // Backend observations, keyed by the backend's descriptor contract.
  // Runtime scope and capabilities govern execution and allocation.
  std::map<std::string, std::string> labels;
};
struct Limit {
  // Exactly one alternative. Fraction base: unique capacity in the arena view.
  std::variant<std::uint64_t, double> bytes_or_capacity_fraction;
};
struct Preallocate {
  // Fraction base: the resolved hard limit; not machine total capacity.
  std::variant<std::uint64_t, double> bytes_or_limit_fraction;
};
struct ArenaOptions {
  std::string domain; // AllocationDomain ID, singleton Pool ID, or empty for an explicit pool grant
  std::vector<std::string> allowed_pools; // empty = all permitted domain members
  Limit hard_limit;
  Preallocate initial;
  std::uint64_t grow_by_bytes; // zero grows only by the requested backing
  std::uint64_t retain_idle_bytes;
  std::uint64_t page_bytes; // fixed Q; 0 = use resolved pool quantum
  BackingMode backing;
  bool allow_growth;
  bool allow_domain_fallback = true;
};
struct AllocateRequest {
  std::uint64_t bytes;
  /// First candidate for reuse or growth. With fallback enabled, eligible
  /// existing ranges are tried before growing backing in the preferred pool.
  std::optional<std::string> preferred_pool;
  bool allow_domain_fallback = true; // request may narrow the arena policy
  /// Assemble a continuous virtual range from cached or new pages in eligible pools.
  bool allow_split = false;
  std::vector<std::string> allowed_pools; // empty uses the full arena grant
  /// Zero requests a page-aligned range with the arena's backing permissions.
  /// A nonzero alignment up to the arena page size permits a non-exportable slice.
  std::uint64_t suballocation_alignment_bytes = 0;
  std::uint64_t base_alignment_bytes = 0; // alignment of the continuous VA, independent of page charge
};
struct CompletionToken {
  std::string id;
  std::string invocation;
  std::uint64_t binding_generation;
};
struct QuiescenceToken {
  std::string id;
}; // runtime validates fence provenance

enum class EventState { pending, succeeded, failed, cancelled };
struct EventStatus {
  EventState state;
  bool accesses_stopped; // failure/cancellation alone never authorizes reuse
  std::optional<Error> error;
};
struct ExternalEvent {
  std::string backend; // registered adapter, e.g. CUDA stream / MPI request / CPU task
  std::any handle; // process-local; never serialized
  std::shared_ptr<void> owner;
};
struct InvocationContext;
class EventService {
public:
  virtual ~EventService() = default;
  virtual Result<CompletionToken> import_event(const ExternalEvent&, const InvocationContext&) = 0;
  virtual Result<EventStatus> query(const CompletionToken&) const = 0;
  virtual Result<EventStatus> wait(const CompletionToken&) = 0;
  virtual Result<CompletionToken> join(std::span<const CompletionToken>, const InvocationContext&) = 0;
  virtual Result<void> request_cancel(const CompletionToken&) = 0;
  /** Relinquish tokens after their last consumer. All must be terminal with
   * stopped accesses. Joins retain their own dependency references. */
  virtual Result<void> release(std::span<const CompletionToken>) = 0;
};
enum class ProgressMode { unknown, caller_driven, cooperative, dedicated_agent, autonomous };
struct ProgressCapabilities {
  ProgressMode mode;
  std::optional<std::string> progress_agent;
  std::uint64_t max_inflight; // 0 = unknown, never unlimited by inference
  bool chunk_completion;
  bool concurrent_invocations;
};
struct EventBinding {
  std::string port;
  CompletionToken event;
};
class ImportedMemory;
struct ExternalBinding {
  std::string symbol; // invocation-local plan symbol, e.g. input; not view().id
  std::shared_ptr<ImportedMemory> memory;
};
struct InvocationContext {
  InvocationStamp stamp; // unique replay and current binding generation
  std::vector<EventBinding> events;
  std::vector<ExternalBinding> external; // no runtime-global symbol registry
};
struct Submission {
  std::vector<std::string> accepted_commands;
  std::optional<Error> submission_error; // partial acceptance is not rolled back
  CompletionToken source_reusable;
  CompletionToken target_visible;
  CompletionToken finished; // runtime retains resources until accesses have stopped
};
struct PhysicalAllocationRecord {
  std::string identity; // backend-certified physical identity, deduplicates imported aliases
  std::string owner;
  std::string capacity_group;
  std::uint64_t committed_bytes;
  std::vector<PlacedSegment> placement;
  bool charged_to_this_runtime; // false for references to another owner's backing
};
struct ResidencyObservation {
  std::string physical_identity; // empty when the observed range spans distinct identities
  std::optional<std::uint64_t> resident_bytes; // unknown is not zero
  std::vector<PlacedSegment> observed_placement;
  bool complete;
  std::uint64_t sample_epoch;
};
struct MemoryObservation {
  std::vector<PhysicalAllocationRecord> allocations;
  std::vector<ResidencyObservation> residency;
  std::optional<std::uint64_t> unmanaged_committed_bytes;
};

class SharedBacking;
/** An ordered slice of physical backing in a logical range. */
struct BackingSlice {
  std::shared_ptr<SharedBacking> backing;
  std::uint64_t offset_bytes;
  std::uint64_t size_bytes;
};
using BackingRange = std::vector<BackingSlice>;
class VirtualReservation;
class MappedRange;
class PlanLease;
class PreparedAddresses;
class BackingSet;
class MemoryBinding;
class LayoutAgreement;
namespace details {
struct AllocationAccess;
}
class Allocation {
public:
  Allocation(Allocation&&) noexcept;
  Allocation& operator=(Allocation&&) noexcept;
  ~Allocation();
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  const AllocationInfo& info() const;
  // A successful pointer belongs to address_space and meets the requested alignment.
  Result<void*> data() const;
  /// Export the backing of a single physical range.
  Result<std::shared_ptr<SharedBacking>> export_backing() const;
  /** Export the exact mapped range in virtual address order. */
  Result<BackingRange> export_range() const;

private:
  friend struct details::AllocationAccess;
  struct Impl;
  explicit Allocation(std::unique_ptr<Impl>) noexcept;
  std::unique_ptr<Impl> impl_;
};
struct PhysicalBackingLocation {
  std::string identity;
  std::uint64_t offset_bytes;
};
class SharedBacking {
public:
  virtual ~SharedBacking() = default;
  virtual const AllocationInfo& info() const = 0;
  /** Physical identity and offset certified by the backing's owning backend. */
  virtual Result<PhysicalBackingLocation> physical_location() const = 0;
  // Backend-specific export handle; lifetime owned by SharedBacking.
  virtual Result<std::any> export_handle() const = 0;
  /** Remove the import name from an owned root after peers have imported it.
   * Existing mappings retain their backing and remain valid.
   */
  virtual Result<void> withdraw_export() const = 0;
};
class VirtualReservation {
public:
  virtual ~VirtualReservation() = default;
  virtual std::uint64_t size_bytes() const = 0;
  virtual std::uint64_t page_bytes() const = 0;
};
class PinnedMapping;
class MappedRange {
public:
  virtual ~MappedRange() = default;
  virtual Result<void*> data() const = 0;
  virtual std::uint64_t generation() const = 0;
  /** Read backend mapping metadata while pinning the active generation. */
  static Result<PinnedMapping> pin(std::shared_ptr<MappedRange>, const std::string& id);

private:
  // Dispatch in the DSO that created the mapping. Native implementations may
  // be private types in independently linked runtime and provider extensions.
  virtual Result<PinnedMapping> pin_view(std::shared_ptr<MappedRange>, const std::string& id) const;
};
struct MapRequest {
  std::uint64_t backing_offset_bytes;
  std::uint64_t target_offset_bytes;
  std::uint64_t size_bytes;
};
class PlanLease {
public:
  virtual ~PlanLease() = default; // cancel unused grants; does not own mappings
};
struct VirtualAddress {
  std::string address_space;
  std::uint64_t value; // a reserved address, not permission to dereference
};
class PreparedAddresses {
public:
  virtual ~PreparedAddresses() = default;
  virtual Result<VirtualAddress> slot(const std::string& id) const = 0;
};
class LayoutAgreement {
public:
  virtual ~LayoutAgreement() = default;
  virtual const std::string& digest() const = 0;
  virtual std::uint64_t generation() const = 0;
};
class BackingSet {
public:
  virtual ~BackingSet() = default;
  virtual std::span<const AllocationInfo> owned_allocations() const = 0;
  virtual std::vector<std::string> accessible_backings() const = 0;
  /// Return one local shareable root for publication. Imported roots cannot be re-exported.
  virtual Result<std::shared_ptr<SharedBacking>> owned_backing(const std::string&) const = 0;
};
class MemoryBinding {
public:
  virtual ~MemoryBinding() = default;
  virtual Result<void*> slot(const std::string& id) const = 0;
  virtual std::uint64_t generation() const = 0;
  virtual Result<void> record_use(CompletionToken) = 0;
};
struct MappingCapabilities {
  std::uint64_t page_bytes;
  bool reserve_without_backing;
  bool shareable;
  bool remappable;
  bool stable_address_rebind;
  bool partial_backing_map; // otherwise lower backing into independent map chunks
  std::optional<std::uint64_t> max_backing_bytes;
  std::optional<std::uint64_t> max_region_bytes;
  std::optional<std::uint64_t> max_mapping_bytes;
  bool multiple_mappings = true; // false: at most one active whole-root VA mapping
};
struct ExternalMemoryView {
  std::string id; // import label, never a plan symbol or physical identity
  VirtualAddress address;
  std::uint64_t bytes;
  std::optional<std::string> known_pool;
  std::shared_ptr<void> owner; // lifetime token; no ownership transfer implied
  bool read_only;
  std::optional<PhysicalAllocationRecord> accounting;
};
namespace details { class LinuxMappedRange; }
class PinnedMapping {
public:
  const ExternalMemoryView& view() const { return view_; }
  const TransferEndpoint& endpoint() const { return endpoint_; }

private:
  friend class details::LinuxMappedRange;
  PinnedMapping(ExternalMemoryView view, TransferEndpoint endpoint)
      : view_(std::move(view)), endpoint_(std::move(endpoint)) {}
  ExternalMemoryView view_;
  TransferEndpoint endpoint_;
};
inline Result<PinnedMapping> MappedRange::pin(std::shared_ptr<MappedRange> mapping, const std::string& id) {
  if (!mapping || !mapping.use_count() || id.empty())
    return {Error{"invalid_argument", "mapping pin needs an owning mapping and a label"}};
  const auto* range = mapping.get();
  return range->pin_view(std::move(mapping), id);
}
inline Result<PinnedMapping> MappedRange::pin_view(std::shared_ptr<MappedRange>, const std::string&) const {
  return {Error{"invalid_argument", "this mapping does not support a pinned view"}};
}
class ImportedMemory {
public:
  virtual ~ImportedMemory() = default;
  virtual const ExternalMemoryView& view() const = 0;
  virtual Result<TransferEndpoint> endpoint() const = 0;
  virtual Result<MemoryDescriptor> describe(const std::string& symbol) const = 0;
  virtual MappingCapabilities mapping_capabilities() const = 0;
};
class MemoryCostModel {
public:
  virtual ~MemoryCostModel() = default;
  virtual Result<std::vector<TransferCandidate>> candidates(const ResourceView&, const TransferEndpoint&,
                                                            const TransferEndpoint&) const = 0;
  virtual Result<CostEstimate> estimate(const ResourceView&, const TransferQuery&, const CostContext&) const = 0;
  virtual Result<CostEstimate> estimate_access(const ResourceView&, const AccessQuery&, const CostContext&) const = 0;
  virtual Result<CostEstimate> estimate_schedule(const ResourceView&, const CostPlan&, const CostContext&) const = 0;
};
class MemoryArena {
public:
  virtual ~MemoryArena() = default;
  virtual const std::string& id() const = 0;
  /// The pool or allocation-domain identity, independent of the local grant.
  virtual const std::string& domain() const = 0;
  /// Pools in the authorized allocation domain, in fallback order.
  virtual const std::vector<std::string>& allowed_pools() const = 0;
  /// Resolve the preferred pool and permitted domain fallback for a new allocation.
  virtual Result<std::vector<std::string>> allocation_pools(const AllocateRequest&) const = 0;
  virtual BudgetSnapshot snapshot() const = 0;
  /// Largest reusable, page-aligned interval per pool, without live admission.
  virtual std::map<std::string, std::uint64_t> cached_intervals() const = 0;
  virtual std::uint64_t page_bytes() const = 0;
  /// Reuse eligible backing in candidate order before any growth.
  /// A split request can combine cached ranges into one virtual allocation.
  virtual Result<Allocation> allocate(const AllocateRequest&) = 0;
  virtual Result<void> record_use(Allocation&, CompletionToken) = 0;
  virtual Result<void> release(Allocation&&, CompletionToken last_use) = 0;
  virtual Result<std::uint64_t> trim(std::uint64_t retain_idle_bytes) = 0;
  virtual BackingMode backing_mode() const = 0;
  /// Return unused active capacity and report bytes converted to arena backing.
  virtual Result<std::uint64_t> finish_budget() = 0;
};
/** Identity namespace of a capacity comparison made during plan estimation. */
enum class CapacityLimitKind { capacity_group, pool, constraint };
/** One failed comparison, using the exact operands of the capacity check.
 * A capacity-group comparison charges fresh backing after selected cache reuse;
 * a pool comparison charges the total owned request; a constraint comparison
 * charges fresh backing across all member groups. These are snapshot diagnostics,
 * not grants or a promise that a later admission observes the same availability.
 */
struct CapacityShortfall {
  CapacityLimitKind kind;
  std::string id;
  std::uint64_t requested_bytes;
  std::uint64_t available_bytes;
};
/** Capacity estimate without accepting a grant or allocating backing.
 * LinuxRuntime records every failed group/pool/constraint comparison in
 * shortfalls; feasible is true exactly when that list is empty. Recipe
 * validation and query errors still return an error rather than a shortfall.
 */
struct PlanEstimate {
  std::map<std::string, std::uint64_t> peak_bytes_by_capacity_group;
  std::map<std::string, std::uint64_t> cached_reuse_bytes_by_capacity_group;
  std::map<std::string, std::uint64_t> new_backing_bytes_by_capacity_group;
  bool feasible;
  std::vector<CapacityShortfall> shortfalls;
};
class MemoryQueries {
public:
  virtual ~MemoryQueries() = default;
  /** Sample the current budget for exact plan admission. Sampling retains
   * issued automatic credits. The caller's unused ordinary-page credit in
   * the requested groups can be applied when reserving a plan.
   */
  virtual BudgetSnapshot snapshot(const ResourceView&, std::span<MemoryArena* const> caches = {}) const = 0;
  virtual Result<void> validate_recipe(const ResourceView&, const MemoryRecipe&) const = 0;
  virtual Result<PlanEstimate> estimate(const ResourceView&, const MemoryRecipe&,
                                        std::span<MemoryArena* const> caches = {}) const = 0;
  virtual const MemoryCostModel& costs() const = 0;
  virtual Result<ProgressCapabilities> progress(const ResourceView&, const std::string& method,
                                                const std::optional<std::string>& route) const = 0;
  virtual Result<OperandEnvironment> describe_operands(const ResourceView&, const MemoryRecipe&,
                                                       std::span<const MemoryDescriptor> external) const = 0;
  virtual Result<void> validate_commands(const ResourceView&, const MemoryCommandPlan&,
                                         const OperandEnvironment&) const = 0;
  virtual Result<CostPlan> cost_plan(const ResourceView&, const MemoryCommandPlan&,
                                     const OperandEnvironment&) const = 0;
  virtual Result<MappingCapabilities> mapping_capabilities(const ResourceView&,
                                                           std::span<const std::string> pools,
                                                           BackingMode mode = BackingMode::shareable_remappable) const = 0;
  virtual Result<ResolvedPlacement> resolve_placement(const ResourceView&, const PlacementPlan&, std::uint64_t bytes,
                                                      BackingMode, std::span<const AccessMode>) const = 0;
  virtual Result<bool> compatible_overlap(const ResolvedPlacement&, std::uint64_t left_offset, const ResolvedPlacement&,
                                          std::uint64_t right_offset, std::uint64_t bytes) const = 0;
};
class MemoryRuntime : public MemoryQueries {
public:
  virtual ~MemoryRuntime() = default;
  virtual const std::string& participant() const = 0;
  /** Opaque shared-capacity coordinator identity for runtime participants.
   * nullopt means independent process accounting. Compare within a host before
   * sharing roots; never persist this launch identity in a placement/cache key. */
  virtual std::optional<std::string> capacity_authority() const = 0;
  virtual const ResourceGraph& physical_graph() const = 0;
  virtual const PerformanceDatabase& performance() const = 0;
  virtual EventService& events() = 0;
  virtual Result<MemoryObservation> observe(const ResourceView&) const = 0;
  /** Sample actual placement of a live external range, without touching pages,
   * moving data or charging capacity. Offsets are relative to the supplied
   * range. known_pool is not evidence and is ignored. Incomplete observations
   * retain unknown pages as gaps; sample_epoch is process-local, not a durable
   * placement or ownership guarantee. The caller retains the range's owner.
   */
  virtual Result<ResidencyObservation> observe_external(const ResourceView&, const ExternalMemoryView&) const = 0;
  virtual Result<Scope> current_scope() const = 0;
  /** Refresh free physical capacity between materialization transactions. */
  virtual Result<void> refresh_available() = 0;
  virtual Result<ResourceView> view(const Scope&) const = 0;
  virtual std::vector<BackendDescriptor> describe_bindings() const = 0;
  virtual std::vector<std::string> arena_ids() const = 0;
  virtual Result<std::shared_ptr<MemoryArena>> arena(const std::string& id) = 0;
  virtual Result<std::shared_ptr<MemoryArena>> create_arena(const ResourceView&, const ArenaOptions&) = 0;
  /** Allocate backing with the request's page quantum. A stronger base
   * alignment reserves virtual address space without changing page charge.
   */
  virtual Result<Allocation> allocate(const ResourceView&, const BackingRequest&,
                                      std::uint64_t base_alignment_bytes = 0) = 0;
  /** Allocate one logical range using ordered placement tiers. Try single pool
   * and optional split placement within each tier before extending the grant.
   * A zero page quantum uses the backend's pool geometry. */
  virtual Result<Allocation> allocate_range(const ResourceView&, const AllocateRequest&,
                                            BackingMode, std::uint64_t page_bytes = 0) = 0;
  /** Admit the supplied recipe under the runtime's capacity constraints.
   * A supplied epoch requires the caller's snapshot to remain current. An
   * absent epoch checks the exact recipe against live capacity at admission.
   * An empty cache list uses the runtime's compatible registered arenas.
   * Reclaiming idle physical capacity is independent of direct cache reuse. */
  virtual Result<std::unique_ptr<PlanLease>> reserve(const ResourceView&, const MemoryRecipe&,
                                                     std::optional<std::uint64_t> budget_epoch,
                                                     std::span<MemoryArena* const> caches = {}) = 0;
  virtual Result<std::shared_ptr<ImportedMemory>> import_memory(const ResourceView&, const ExternalMemoryView&) = 0;
  /** Import a complete, live backend mapping using its recorded access rights
   * and backing placement. The import owns the mapping and pins its generation
   * until all copies of the import and its owner are released. Use import_memory
   * for independently owned addresses. Callers must leave the mapping under
   * backend control for the lifetime of the import. */
  virtual Result<std::shared_ptr<ImportedMemory>> import_mapping(const ResourceView&,
    std::shared_ptr<MappedRange>, const std::string& id) = 0;
  /** Describe current mappings for owned external ranges in one binding transaction.
   * A failed entry does not attest any part of its range.
   */
  virtual Result<std::vector<Result<MemoryDescriptor>>> describe_external_batch(
    const ResourceView&, std::span<const ExternalMemoryView>) = 0;
  /// Flexible reservations accept only private movable recipes. Virtual
  /// geometry stays exact while each generation validates its own placement.
  virtual Result<std::shared_ptr<PreparedAddresses>> prepare_addresses(
      const ResourceView&, const AddressLayout&, bool flexible_private = false) = 0;
  virtual Result<std::unique_ptr<LayoutAgreement>> agree_layout(const DistributedLayout&) = 0;
  virtual Result<std::shared_ptr<BackingSet>> exchange_backing(const LayoutAgreement&,
                                                               std::shared_ptr<BackingSet> owned) = 0;
  virtual Result<std::shared_ptr<BackingSet>> acquire_backing(const ResourceView&, const MemoryRecipe&, PlanLease&) = 0;
  virtual Result<std::unique_ptr<MemoryBinding>> bind(const ResourceView&, const MemoryRecipe&,
                                                      std::shared_ptr<PreparedAddresses>, std::shared_ptr<BackingSet>,
                                                      const LayoutAgreement* agreement = nullptr) = 0;
  virtual Result<QuiescenceToken> quiesce(MemoryBinding&, std::span<const CompletionToken>) = 0;
  virtual Result<void> unbind(MemoryBinding&, const QuiescenceToken&) = 0;
  virtual Result<CompletionToken> begin_shared(const SharedRange&) = 0;
  virtual Result<CompletionToken> publish_shared(const SharedRange&, CompletionToken producer_ready) = 0;
  virtual Result<CompletionToken> acquire_shared(const SharedRange&) = 0;
  // Completion means ALL required participants retired, not merely local free.
  virtual Result<CompletionToken> retire_shared(const SharedRange&,
                                                std::span<const CompletionToken> local_last_uses) = 0;
  virtual Result<QuiescenceToken> quiesce(MappedRange&, std::span<const CompletionToken>) = 0;
  virtual Result<std::unique_ptr<VirtualReservation>>
  reserve_address(const std::string& address_space, std::uint64_t bytes, std::uint64_t page_bytes) = 0;
  virtual Result<std::unique_ptr<MappedRange>> map(VirtualReservation&, std::shared_ptr<SharedBacking>,
                                                   const MapRequest&) = 0;
  virtual Result<void> rebind(MappedRange&, std::shared_ptr<SharedBacking>, const MapRequest&,
                              const QuiescenceToken&) = 0;
  // Resolve fresh operands from binding + invocation imports; snapshots are not authority.
  virtual Result<OperandEnvironment> resolve_operands(const ResourceView&, MemoryBinding&,
                                                      const InvocationContext&) const = 0;
  // Result error: nothing accepted. Partial success returns Submission + error.
  // Kernel calls belong to the graph executor, not this byte-level runtime.
  virtual Result<Submission> submit(const ResourceView&, const MemoryCommandPlan&, MemoryBinding&,
                                    const InvocationContext&) = 0;
  /** Estimate the capacity of one allocation across the requested pools
   * using local accounting and the last available observation. This does
   * not query other ranks or refresh physical capacity. Allocation still
   * requires admission under the current budget.
   */
  // Local advisory capacity for a potentially split range, deduplicated by capacity group.
  virtual std::uint64_t capacity_hint(const ResourceView&, std::span<const std::string> pools) const = 0;
  /// Transfer a backing-only lease to an arena. Growth can redeem bytes once
  /// without taking a second physical-capacity reservation.
  /// An empty backing recipe scopes cache reuse without reserving capacity or
  /// narrowing the arena's allocation tiers.
  virtual Result<void> activate_arena_budget(MemoryArena&, const MemoryRecipe&, PlanLease&) = 0;
  using ArenaReservation = std::pair<std::unique_ptr<PlanLease>, MemoryRecipe>;
  /// Hold reusable arena ranges and fresh page credit as one backing-only
  /// lease. Placement and admission use the same shared physical observation.
  /// No new pages are mapped until activation and subsequent redemption.
  virtual Result<ArenaReservation> reserve_arena_budget(
      const ResourceView&, MemoryArena&, std::uint64_t bytes, std::span<const std::string> pools) = 0;
  /// Static per-group capacity limits for contract identity. No shared
  /// admission, physical sampling or consultation of outstanding grants.
  virtual std::map<std::string, std::uint64_t> group_hard_limits() const = 0;
};
// The runtime policy installs shared domain caps before any arena/direct allocation.
Result<std::unique_ptr<MemoryRuntime>>
open_runtime(const std::string& hardware_toml, const std::optional<std::string>& runtime_policy_toml = std::nullopt,
             const std::optional<std::string>& calibration_toml = std::nullopt);
// Serialization contains integer offsets and symbolic IDs, never runtime handles.
// Standard TOML integers are signed 64-bit: larger uint64 values return an error.
Result<std::string> recipe_to_toml(const MemoryRecipe&);
Result<MemoryRecipe> recipe_from_toml(std::string_view);
Result<std::string> layout_to_toml(const DistributedLayout&);
Result<DistributedLayout> layout_from_toml(std::string_view);
// END API TYPES
} // namespace vecops::memory::model
