// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/runtime/detail/ControlSlots.h"
#include "vecops/platform/Isolation.h"
#include "vecops/comm/MpiProgress.h"
#include "MpiRelay.h"

#include <mpi.h>

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>

namespace vecops::comm {
namespace {

void check_mpi(int result, MPI_Comm comm) noexcept {
  if (result == MPI_SUCCESS) return;
  char message[MPI_MAX_ERROR_STRING];
  int count = 0;
  MPI_Error_string(result, message, &count);
  std::fprintf(stderr, "vecops MPI progress: %.*s\n", count, message);
  MPI_Abort(comm, result);
  std::abort();
}

size_t checked_capacity(size_t count) {
  if (!count || count > INT_MAX)
    throw std::invalid_argument("vecops MPI queue capacity must be in [1, INT_MAX]");
  return count;
}

struct RequestOwner {
  MpiBatch* batch;
  bool receive;
};

void require_world() {
  int initialized = 0, finalized = 0;
  check_mpi(MPI_Initialized(&initialized), MPI_COMM_WORLD);
  check_mpi(MPI_Finalized(&finalized), MPI_COMM_WORLD);
  if (!initialized || finalized)
    throw std::invalid_argument("vecops MPI progress requires a live MPI world");
}

void require_executor(ProgressExecutor& executor) {
  // MPI_SERIALIZED permits precisely one thread inside MPI. Discover the
  // thread level before the first source is attached and reuse it for groups.
  static std::mutex bootstrap;
  static std::thread::id initialization_thread;
  static int provided = MPI_THREAD_SINGLE;
  std::lock_guard lock(bootstrap);
  if (initialization_thread == std::thread::id{}) {
    require_world();
    int is_main = 0;
    check_mpi(MPI_Is_thread_main(&is_main), MPI_COMM_WORLD);
    if (is_main) {
      check_mpi(MPI_Query_thread(&provided), MPI_COMM_WORLD);
      initialization_thread = std::this_thread::get_id();
    }
  }
  if (initialization_thread != std::this_thread::get_id())
    throw std::invalid_argument("construct the vecops MPI group on the MPI initialization thread");
  if (provided < (executor.dedicated() ? MPI_THREAD_SERIALIZED : MPI_THREAD_FUNNELED))
    throw std::invalid_argument("MPI thread support is below the communication owner's requirement");
}

MPI_Datatype native_element(MpiElement element) noexcept {
  switch (element) {
  case MpiElement::byte: return MPI_BYTE;
  case MpiElement::u8: return MPI_UINT8_T;
  case MpiElement::i8: return MPI_INT8_T;
  case MpiElement::i16: return MPI_INT16_T;
  case MpiElement::i32: return MPI_INT32_T;
  case MpiElement::i64: return MPI_INT64_T;
  case MpiElement::f32: return MPI_FLOAT;
  case MpiElement::f64: return MPI_DOUBLE;
  }
  std::abort();
}

MPI_Op native_reduction(MpiReduction reduction) noexcept {
  switch (reduction) {
  case MpiReduction::sum: return MPI_SUM;
  case MpiReduction::product: return MPI_PROD;
  case MpiReduction::minimum: return MPI_MIN;
  case MpiReduction::maximum: return MPI_MAX;
  }
  std::abort();
}

int start_collective(const MpiCollective& operation, MPI_Comm comm, MPI_Request* request) noexcept {
  const auto type = native_element(operation.element);
  const int count = operation.count;
  // Some tensor runtimes return null for a zero-element allocation.
  static std::byte unused;
  const auto* source = operation.source ? operation.source : &unused;
  auto* destination = operation.destination ? operation.destination : &unused;
  switch (operation.operation) {
  case MpiOperation::barrier:
    return MPI_Ibarrier(comm, request);
  case MpiOperation::broadcast:
    return MPI_Ibcast(destination, count, type, operation.root, comm, request);
  case MpiOperation::scatter:
    return MPI_Iscatter(source, count, type, destination, count, type, operation.root, comm, request);
  case MpiOperation::all_gather:
    return MPI_Iallgather(source, count, type, destination, count, type, comm, request);
  case MpiOperation::all_gather_v:
    return MPI_Iallgatherv(source, count, type, destination, operation.receive_counts.data(),
                          operation.receive_offsets.data(), type, comm, request);
  case MpiOperation::all_to_all:
    return MPI_Ialltoall(source, count, type, destination, count, type, comm, request);
  case MpiOperation::all_to_all_v:
    return MPI_Ialltoallv(source, operation.send_counts.data(), operation.send_offsets.data(), type,
                         destination, operation.receive_counts.data(), operation.receive_offsets.data(),
                         type, comm, request);
  case MpiOperation::all_reduce:
    return MPI_Iallreduce(operation.source == operation.destination && operation.source ? MPI_IN_PLACE : source,
                          destination, count, type, native_reduction(operation.reduction), comm, request);
  }
  return MPI_ERR_OP;
}

} // namespace

struct MpiProgress::State {
  runtime::detail::ControlSlots<std::atomic<size_t>, std::atomic<size_t>,
                               std::atomic<uint64_t>> controls;
  auto& head() noexcept { return controls.get<0>(); }
  auto& tail() noexcept { return controls.get<1>(); }
  auto& completions() noexcept { return controls.get<2>(); }
  State(MPI_Comm group, size_t max_batches, size_t max_requests)
      : controls(platform::isolation().inter_numa), queue(checked_capacity(max_batches)),
        requests(checked_capacity(max_requests), MPI_REQUEST_NULL),
        owners(max_requests), indices(max_requests) {
    require_world();
    int* bound = nullptr;
    int found = 0;
    check_mpi(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &bound, &found), MPI_COMM_WORLD);
    if (!found || !bound)
      throw std::runtime_error("vecops MPI communicator lacks MPI_TAG_UB");
    tag_bound = *bound;
    check_mpi(MPI_Comm_dup(group, &comm), MPI_COMM_WORLD);
    check_mpi(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN), comm);
    check_mpi(MPI_Comm_rank(comm, &rank), comm);
    check_mpi(MPI_Comm_size(comm, &size), comm);
  }

  ~State() {
    if (active || active_relay || head().load(std::memory_order_relaxed) != tail().load(std::memory_order_relaxed))
      check_mpi(MPI_ERR_PENDING, comm);
    check_mpi(MPI_Comm_free(&comm), MPI_COMM_WORLD);
  }

  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 0;
  int tag_bound = 0;
  std::vector<MpiBatch*> queue;
  std::vector<MPI_Request> requests;
  std::vector<RequestOwner> owners;
  std::vector<int> indices;
  size_t active = 0;
  MpiBatch* active_relay = nullptr;
};

struct MpiBatch::State {
  State(const MpiProgress* engine, std::span<const MpiTransfer> messages) : owner(engine) {
    transfers.reserve(messages.size());
    for (const auto& message : messages)
      if (message.destination) transfers.push_back(message);
    receive_count = transfers.size();
    for (const auto& message : messages)
      if (message.source) transfers.push_back(message);
  }
  State(const MpiProgress* engine, MpiCollective operation)
      : owner(engine), collective(std::move(operation)), receive_count(1) {}
  State(const MpiProgress* engine, std::unique_ptr<MpiRelay> operation)
      : owner(engine), relay(std::move(operation)), receive_count(1) {}

  const MpiProgress* owner;
  std::vector<MpiTransfer> transfers;
  std::optional<MpiCollective> collective;
  std::unique_ptr<MpiRelay> relay;
  size_t receive_count = 0;
  size_t remaining = 0;
  size_t receive_remaining = 0;
};

std::size_t MpiBatch::storage_stride() {
  return std::max({std::bit_ceil(sizeof(MpiBatch)), alignof(State), platform::isolation().inter_numa});
}

template <class Request>
std::unique_ptr<MpiBatch> MpiBatch::create(const MpiProgress* owner, Request&& request) {
  const auto stride = storage_stride();
  constexpr auto overhead = sizeof(void*) + sizeof(State);
  if (stride > (std::numeric_limits<std::size_t>::max() - overhead) / 2) throw std::bad_alloc();
  const auto bytes = stride + sizeof(State);
  auto available = bytes + stride - 1;
  // Align inside one ordinary allocation. The prefix retains the allocation
  // address, while the pollable handle owns the entire first isolation slot.
  std::unique_ptr<void, decltype([](void* pointer) { ::operator delete(pointer); })> storage(
      ::operator new(available + sizeof(void*)));
  auto* raw = storage.get();
  void* aligned = static_cast<std::byte*>(raw) + sizeof(raw);
  std::align(stride, bytes, aligned, available);
  auto* base = static_cast<std::byte*>(aligned);
  std::memcpy(base - sizeof(raw), &raw, sizeof(raw));
  auto* state = ::new (base + stride) State(owner, std::forward<Request>(request));
  auto* batch = ::new (base) MpiBatch(*state);
  storage.release();
  return std::unique_ptr<MpiBatch>(batch);
}

void MpiBatch::operator delete(void* storage) noexcept {
  void* raw;
  std::memcpy(&raw, static_cast<std::byte*>(storage) - sizeof(raw), sizeof(raw));
  ::operator delete(raw);
}

MpiBatch::~MpiBatch() { std::destroy_at(&state_); }

size_t MpiBatch::request_count() const noexcept {
  return state_.collective || state_.relay ? 1 : state_.transfers.size();
}

bool MpiBatch::ready() const noexcept {
  return completion_.load(std::memory_order_acquire) == Completion::complete;
}

bool MpiBatch::receive_ready() const noexcept {
  return completion_.load(std::memory_order_acquire) != Completion::pending;
}

void MpiBatch::mark_submitted() noexcept {
  completion_.store(state_.receive_count ? Completion::pending : Completion::received,
                    std::memory_order_relaxed);
}

void MpiBatch::publish(Completion phase) noexcept {
  completion_.store(phase, std::memory_order_release);
}

void MpiBatch::wait() const noexcept {
  state_.owner->wait(*this);
}

bool MpiBatch::wait_until(std::chrono::steady_clock::time_point deadline) const noexcept {
  return state_.owner->wait_until(*this, deadline);
}

MpiProgress::MpiProgress(size_t max_batches, size_t max_requests)
    : MpiProgress(std::make_unique<State>(MPI_COMM_WORLD, max_batches, max_requests)) {}

MpiProgress::MpiProgress(std::unique_ptr<State> state) : state_(std::move(state)) {}

MpiProgress::MpiProgress(ProgressExecutor& executor, size_t max_batches, size_t max_requests)
    : executor_(&executor) {
  require_executor(executor);
  executor.on_owner_thread([&] {
    state_ = std::make_unique<State>(MPI_COMM_WORLD, max_batches, max_requests);
  });
  attach(executor);
}

MpiProgress::MpiProgress(ProgressExecutor& executor, std::span<const int> members,
                         int transport_tag, size_t max_batches, size_t max_requests)
    : executor_(&executor) {
  require_executor(executor);
  if (members.empty() || members.size() > INT_MAX)
    throw std::invalid_argument("invalid vecops MPI membership size");
  (void)checked_capacity(max_batches);
  (void)checked_capacity(max_requests);
  executor.on_owner_thread([&] {
    int world_rank = -1, world_size = 0, found = 0;
    int* bound = nullptr;
    check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank), MPI_COMM_WORLD);
    check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &world_size), MPI_COMM_WORLD);
    check_mpi(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &bound, &found), MPI_COMM_WORLD);
    std::vector<int> distinct(members.begin(), members.end());
    std::sort(distinct.begin(), distinct.end());
    if (distinct.front() < 0 || distinct.back() >= world_size ||
        std::adjacent_find(distinct.begin(), distinct.end()) != distinct.end() ||
        !std::binary_search(distinct.begin(), distinct.end(), world_rank) ||
        !found || !bound || transport_tag < 0 || transport_tag > *bound)
      throw std::invalid_argument("invalid vecops MPI member ranks or group tag");
    MPI_Group world = MPI_GROUP_NULL, subgroup = MPI_GROUP_NULL;
    MPI_Comm comm = MPI_COMM_NULL;
    check_mpi(MPI_Comm_group(MPI_COMM_WORLD, &world), MPI_COMM_WORLD);
    check_mpi(MPI_Group_incl(world, static_cast<int>(members.size()), members.data(), &subgroup), MPI_COMM_WORLD);
    check_mpi(MPI_Comm_create_group(MPI_COMM_WORLD, subgroup, transport_tag, &comm), MPI_COMM_WORLD);
    check_mpi(MPI_Group_free(&subgroup), MPI_COMM_WORLD);
    check_mpi(MPI_Group_free(&world), MPI_COMM_WORLD);
    try { state_ = std::make_unique<State>(comm, max_batches, max_requests); }
    catch (...) {
      check_mpi(MPI_Comm_free(&comm), MPI_COMM_WORLD);
      throw;
    }
    check_mpi(MPI_Comm_free(&comm), MPI_COMM_WORLD);
  });
  attach(executor);
}

void MpiProgress::attach(ProgressExecutor& executor) {
  try {
    executor.attach(*this);
  } catch (...) {
    executor.on_owner_thread([&] { state_.reset(); });
    throw;
  }
}

MpiProgress::~MpiProgress() {
  if (executor_) {
    executor_->detach(*this);
    executor_->on_owner_thread([&] { state_.reset(); });
  }
}

MpiNodeGroup MpiProgress::for_node_leaders(size_t max_batches, size_t max_requests) {
  (void)checked_capacity(max_batches);
  (void)checked_capacity(max_requests);
  require_world();
  MpiNodeGroup node{};
  int world_size = 0;
  check_mpi(MPI_Comm_rank(MPI_COMM_WORLD, &node.world_rank), MPI_COMM_WORLD);
  check_mpi(MPI_Comm_size(MPI_COMM_WORLD, &world_size), MPI_COMM_WORLD);

  // Linux boot IDs are also used by vecops shared memory. PMIx placement
  // metadata can omit local peers, which fragments MPI_COMM_TYPE_SHARED.
  using BootId = std::array<char, 36>;
  BootId own_boot{};
  std::ifstream file("/proc/sys/kernel/random/boot_id");
  if (!file.read(own_boot.data(), own_boot.size())) own_boot = {};
  std::vector<BootId> boots(world_size);
  check_mpi(MPI_Allgather(own_boot.data(), own_boot.size(), MPI_CHAR, boots.data(), own_boot.size(),
                          MPI_CHAR, MPI_COMM_WORLD), MPI_COMM_WORLD);

  std::unordered_map<std::string_view, int> agents;
  node.rank_agents.reserve(world_size);
  for (int rank = 0; rank < world_size; ++rank) {
    const auto& boot = boots[rank];
    if (!boot.front()) throw std::runtime_error("vecops MPI cannot read each rank's Linux boot ID");
    const auto [it, inserted] = agents.try_emplace(std::string_view(boot.data(), boot.size()), agents.size());
    if (inserted) node.leader_world_ranks.push_back(rank);
    node.rank_agents.push_back(it->second);
    if (boot == own_boot) {
      ++node.local_size;
      if (rank < node.world_rank) ++node.local_rank;
    }
  }
  if (node.leader_world_ranks.size() <= 1) return node;

  MPI_Comm leaders = MPI_COMM_NULL;
  const int color = node.local_rank == 0 ? 0 : MPI_UNDEFINED;
  check_mpi(MPI_Comm_split(MPI_COMM_WORLD, color, node.world_rank, &leaders), MPI_COMM_WORLD);
  if (leaders != MPI_COMM_NULL) {
    auto state = std::make_unique<State>(leaders, max_batches, max_requests);
    check_mpi(MPI_Comm_free(&leaders), MPI_COMM_WORLD);
    node.progress.reset(new MpiProgress(std::move(state)));
  }
  return node;
}

int MpiProgress::rank() const noexcept { return state_->rank; }
int MpiProgress::size() const noexcept { return state_->size; }
int MpiProgress::tag_upper_bound() const noexcept { return state_->tag_bound; }

void MpiProgress::wait(const MpiBatch& batch) const noexcept {
  if (executor_ && executor_->on_owner()) {
    while (!batch.ready()) executor_->progress_once();
    return;
  }
  auto& completions = state_->completions();
  while (!batch.ready()) {
    const auto observed = completions.load(std::memory_order_acquire);
    if (!batch.ready()) completions.wait(observed, std::memory_order_acquire);
  }
}

bool MpiProgress::wait_until(const MpiBatch& batch, std::chrono::steady_clock::time_point deadline) const noexcept {
  while (!batch.ready() && std::chrono::steady_clock::now() < deadline) {
    if (executor_ && executor_->on_owner()) executor_->progress_once();
    else std::this_thread::yield();
  }
  return batch.ready();
}

std::unique_ptr<MpiBatch> MpiProgress::prepare(std::span<const MpiTransfer> transfers) const {
  if (transfers.empty() || transfers.size() > state_->requests.size())
    throw std::invalid_argument("vecops MPI batch exceeds the prepared request window");
  for (const auto& t : transfers) {
    if (t.peer < 0 || t.peer >= size() || t.peer == rank() ||
        t.tag < 0 || t.tag > tag_upper_bound() || t.bytes > INT_MAX ||
        (!!t.source == !!t.destination))
      throw std::invalid_argument("invalid vecops MPI transfer descriptor");
  }
  return MpiBatch::create(this, transfers);
}

std::unique_ptr<MpiBatch> MpiProgress::prepare(MpiCollective operation) const {
  if (operation.count < 0)
    throw std::invalid_argument("invalid MPI collective element count");
  const auto check_vectors = [&](const std::vector<int>& counts, const std::vector<int>& offsets) {
    const auto ranks = static_cast<size_t>(size());
    if (counts.size() != ranks || offsets.size() != ranks)
      throw std::invalid_argument("MPI counts and displacements must match group size");
    for (size_t rank = 0; rank < ranks; ++rank)
      if (counts[rank] < 0 || offsets[rank] < 0)
        throw std::invalid_argument("negative MPI count or displacement");
    return std::any_of(counts.begin(), counts.end(), [](int count) { return count > 0; });
  };
  const auto need = [](bool has_data, const void* buffer) {
    if (has_data && !buffer) throw std::invalid_argument("missing MPI collective payload");
  };
  const auto count = operation.count;
  switch (operation.operation) {
  case MpiOperation::barrier: break;
  case MpiOperation::broadcast:
  case MpiOperation::scatter:
    if (operation.root < 0 || operation.root >= size())
      throw std::invalid_argument("MPI root is outside the group");
    need(count > 0, operation.destination);
    if (operation.operation == MpiOperation::scatter && rank() == operation.root)
      need(count > 0, operation.source);
    break;
  case MpiOperation::all_gather_v:
    need(check_vectors(operation.receive_counts, operation.receive_offsets), operation.destination);
    if (operation.receive_counts[rank()] != count)
      throw std::invalid_argument("local MPI AllGatherv send and receive counts disagree");
    need(count > 0, operation.source);
    break;
  case MpiOperation::all_to_all_v:
    need(check_vectors(operation.send_counts, operation.send_offsets), operation.source);
    need(check_vectors(operation.receive_counts, operation.receive_offsets), operation.destination);
    break;
  case MpiOperation::all_reduce:
    if (operation.element == MpiElement::byte)
      throw std::invalid_argument("MPI reduction needs a numeric element type");
    [[fallthrough]];
  case MpiOperation::all_gather:
  case MpiOperation::all_to_all:
    need(count > 0, operation.source);
    need(count > 0, operation.destination);
    break;
  }
  if (operation.source && operation.source == operation.destination &&
      operation.operation != MpiOperation::all_reduce && operation.operation != MpiOperation::broadcast)
    throw std::invalid_argument("MPI collective requires separate input and output ranges");
  return MpiBatch::create(this, std::move(operation));
}

std::unique_ptr<MpiBatch> MpiProgress::prepare_relay_broadcast(
    std::span<std::byte> payload, int root, std::span<const int> domains,
    std::size_t segment_bytes, std::size_t window) const {
  if (payload.empty() || !payload.data() || root < 0 || root >= size() ||
      domains.size() != static_cast<std::size_t>(size()) || size() < 2 ||
      !segment_bytes || segment_bytes > INT_MAX || !window ||
      window > state_->requests.size() || window - 1 >
          static_cast<std::size_t>(tag_upper_bound()))
    throw std::invalid_argument("invalid MPI relay broadcast geometry");
  return MpiBatch::create(this, std::make_unique<MpiRelay>(
      payload.data(), payload.size(), root, rank(), domains, segment_bytes, window));
}

bool MpiProgress::try_submit(MpiBatch& batch) noexcept {
  auto& s = *state_;
  if (batch.state_.owner != this || !batch.ready()) return false;
  const size_t tail = s.tail().load(std::memory_order_relaxed);
  if (tail - s.head().load(std::memory_order_acquire) == s.queue.size()) return false;
  batch.mark_submitted();
  s.queue[tail % s.queue.size()] = &batch;
  s.tail().store(tail + 1, std::memory_order_release);
  if (executor_ && executor_->dedicated()) executor_->notify();
  return true;
}

void MpiProgress::submit(MpiBatch& batch) {
  if (!executor_ || batch.state_.owner != this || !batch.ready())
    throw std::invalid_argument("MPI submit requires a ready batch and its progress executor");
  if (!executor_->dedicated() && !executor_->on_owner())
    throw std::logic_error("caller-driven MPI requires the initialization thread");
  auto& head = state_->head();
  for (;;) {
    const auto observed = head.load(std::memory_order_acquire);
    if (try_submit(batch)) break;
    if (executor_->dedicated()) head.wait(observed, std::memory_order_acquire);
    else executor_->progress_once();
  }
  if (!executor_->dedicated()) executor_->progress_once();
}

void MpiProgress::abort() {
  const auto stop = [&] { MPI_Abort(state_->comm, MPI_ERR_OTHER); };
  if (executor_) executor_->on_owner_thread(stop);
  else stop();
  std::abort();
}

bool MpiProgress::try_start_on_owner(MpiBatch& batch) noexcept {
  auto& s = *state_;
  if (s.tail().load(std::memory_order_acquire) != s.head().load(std::memory_order_relaxed) ||
      batch.state_.relay || batch.request_count() > s.requests.size() - s.active || !batch.ready())
    return false;
  batch.mark_submitted();
  post(batch);
  return true;
}

bool MpiProgress::complete_request(MpiBatch& batch, bool receive) noexcept {
  auto& request = batch.state_;
  const bool received = receive && --request.receive_remaining == 0;
  if (--request.remaining != 0) {
    if (received) batch.publish(MpiBatch::Completion::received);
    return false;
  }
  batch.publish(MpiBatch::Completion::complete);
  return true;
}

void MpiProgress::post(MpiBatch& batch) noexcept {
  auto& s = *state_;
  auto& request = batch.state_;
  if (request.relay) {
    request.relay->reset();
    s.active_relay = &batch;
    return;
  }
  request.remaining = batch.request_count();
  request.receive_remaining = request.receive_count;
  const auto accept = [&](int result, bool receive) {
    check_mpi(result, s.comm);
    if (s.requests[s.active] == MPI_REQUEST_NULL) {
      --request.remaining;
      if (receive) --request.receive_remaining;
    }
    else s.owners[s.active++] = {&batch, receive};
  };
  if (request.collective) {
    accept(start_collective(*request.collective, s.comm, &s.requests[s.active]), true);
  } else for (const auto& t : request.transfers) {
    auto* request = &s.requests[s.active];
    const bool receive = t.destination != nullptr;
    accept(receive
        ? MPI_Irecv(t.destination, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, request)
        : MPI_Isend(t.source, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, request), receive);
  }
  if (request.remaining == 0) {
    batch.publish(MpiBatch::Completion::complete);
    s.completions().fetch_add(1, std::memory_order_release);
    s.completions().notify_all();
  } else if (request.receive_remaining == 0) {
    batch.publish(MpiBatch::Completion::received);
  }
}

bool MpiProgress::progress() noexcept {
  return advance(std::numeric_limits<std::size_t>::max()).progressed;
}

ProgressResult MpiProgress::advance(std::size_t submit_budget) noexcept {
  if (executor_ && !executor_->on_owner()) std::terminate();
  auto& s = *state_;
  bool progressed = false;
  size_t head = s.head().load(std::memory_order_relaxed);
  const size_t tail = s.tail().load(std::memory_order_acquire);
  size_t posted = 0;
  while (head != tail && posted < submit_budget) {
    auto& batch = *s.queue[head % s.queue.size()];
    if ((batch.state_.relay && s.active_relay) || batch.request_count() > s.requests.size() - s.active) break;
    posted += batch.request_count();
    post(batch);
    ++head;
    progressed = true;
  }
  if (progressed) {
    s.head().store(head, std::memory_order_release);
    if (executor_ && executor_->dedicated()) s.head().notify_one();
  }
  if (s.active_relay) {
    auto& batch = *s.active_relay;
    const auto result = batch.state_.relay->advance(s.comm, submit_budget > posted ? submit_budget - posted : 1,
                                              check_mpi);
    progressed |= result.progressed;
    if (!result.pending) {
      s.active_relay = nullptr;
      batch.publish(MpiBatch::Completion::complete);
      s.completions().fetch_add(1, std::memory_order_release);
      s.completions().notify_all();
    }
  }
  if (!s.active) return {progressed, s.active_relay || head != tail};

  int completed = 0;
  check_mpi(MPI_Testsome(int(s.active), s.requests.data(), &completed, s.indices.data(),
                        MPI_STATUSES_IGNORE), s.comm);
  if (!completed) return {progressed, true};
  if (completed == MPI_UNDEFINED) check_mpi(MPI_ERR_REQUEST, s.comm);
  bool batch_ready = false;
  for (int i = 0; i < completed; ++i) {
    const auto request = s.owners[s.indices[i]];
    batch_ready |= complete_request(*request.batch, request.receive);
  }
  if (batch_ready) {
    s.completions().fetch_add(1, std::memory_order_release);
    s.completions().notify_all();
  }
  size_t active = 0;
  for (size_t i = 0; i < s.active; ++i) {
    if (s.requests[i] == MPI_REQUEST_NULL) continue;
    s.requests[active] = s.requests[i];
    s.owners[active++] = s.owners[i];
  }
  s.active = active;
  return {true, s.active_relay || s.active != 0 || head != tail};
}

} // namespace vecops::comm
