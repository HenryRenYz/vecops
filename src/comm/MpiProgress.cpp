// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/runtime/detail/AtomicWait.h"
#include "vecops/runtime/detail/ControlSlots.h"
#include "vecops/platform/Isolation.h"
#include "vecops/comm/MpiProgress.h"
#include "vecops/comm/details/PhaseTrace.h"

#include <mpi.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace vecops::comm {
namespace {

namespace trace = detail::phase_trace;

using ProfileClock=std::chrono::steady_clock;

bool phase_profile_enabled() noexcept {
  const auto* value=std::getenv("VECOPS_COMM_PROFILE_PHASES");
  return value && std::strcmp(value,"1")==0;
}

uint64_t elapsed(ProfileClock::time_point start) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(ProfileClock::now()-start).count();
}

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
  int receive_bytes;
  trace::Stamp posted;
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

} // namespace

struct MpiProgress::State {
  // Only the producer waits for head. Multiple batch waiters share completions.
  runtime::detail::ControlSlots<runtime::detail::AtomicWaitCounter<size_t>, std::atomic<size_t>,
                               runtime::detail::AtomicWait64> controls;
  auto& head() noexcept { return controls.get<0>(); }
  auto& tail() noexcept { return controls.get<1>(); }
  auto& completions() noexcept { return controls.get<2>(); }
  State(MPI_Comm group, size_t max_batches, size_t max_requests, bool owns_group = false)
      : controls(platform::isolation().inter_numa), queue(checked_capacity(max_batches)),
        requests(checked_capacity(max_requests), MPI_REQUEST_NULL),
        owners(max_requests), indices(max_requests), statuses(max_requests) {
    require_world();
    int* bound = nullptr;
    int found = 0;
    check_mpi(MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &bound, &found), MPI_COMM_WORLD);
    if (!found || !bound)
      throw std::runtime_error("vecops MPI communicator lacks MPI_TAG_UB");
    tag_bound = *bound;
    if (owns_group) comm=group;
    else check_mpi(MPI_Comm_dup(group, &comm), MPI_COMM_WORLD);
    check_mpi(MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN), comm);
    check_mpi(MPI_Comm_rank(comm, &rank), comm);
    check_mpi(MPI_Comm_size(comm, &size), comm);
  }

  ~State() {
    if (active || head().load(std::memory_order_relaxed) != tail().load(std::memory_order_relaxed))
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
  std::vector<MPI_Status> statuses;
  size_t active = 0;
  const bool profile_enabled = phase_profile_enabled();
  std::atomic<uint64_t> post_calls{0}, post_ns{0}, poll_calls{0}, poll_ns{0}, completed_requests{0};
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
  const MpiProgress* owner;
  std::vector<MpiTransfer> transfers;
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
  return state_.transfers.size();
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
    try { state_ = std::make_unique<State>(comm,max_batches,max_requests,true); }
    catch (...) {
      check_mpi(MPI_Comm_free(&comm), MPI_COMM_WORLD);
      throw;
    }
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

int MpiProgress::rank() const noexcept { return state_->rank; }
int MpiProgress::size() const noexcept { return state_->size; }
int MpiProgress::tag_upper_bound() const noexcept { return state_->tag_bound; }
MpiProgress::Profile MpiProgress::profile() const noexcept {
  const auto load=[](const auto& counter) {return counter.load(std::memory_order_relaxed);};
  const auto& s=*state_;
  return {load(s.post_calls),load(s.post_ns),load(s.poll_calls),load(s.poll_ns),load(s.completed_requests)};
}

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
  const trace::Scope timing(trace::Kind::wait, "mpi.wait", !batch.ready());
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

bool MpiProgress::try_submit(MpiBatch& batch) noexcept {
  auto& s = *state_;
  if (batch.state_.owner != this || !batch.ready()) return false;
  const size_t tail = s.tail().load(std::memory_order_relaxed);
  if (tail - s.head().load(std::memory_order_acquire) == s.queue.size()) return false;
  batch.mark_submitted();
  s.queue[tail % s.queue.size()] = &batch;
  s.tail().store(tail + 1, std::memory_order_release);
  if (executor_) executor_->notify();
  return true;
}

size_t MpiProgress::submission_slots() const noexcept {
  auto& s = *state_;
  const auto tail = s.tail().load(std::memory_order_relaxed);
  return s.queue.size() - (tail - s.head().load(std::memory_order_acquire));
}

size_t MpiProgress::try_submit_prefix(std::span<MpiBatch* const> batches) noexcept {
  auto& s = *state_;
  const auto tail = s.tail().load(std::memory_order_relaxed);
  const auto limit = std::min(batches.size(), s.queue.size() - (tail - s.head().load(std::memory_order_acquire)));
  size_t count = 0;
  for (; count < limit; ++count) {
    auto* batch = batches[count];
    if (!batch || batch->state_.owner != this || !batch->ready()) break;
    batch->mark_submitted();
    s.queue[(tail + count) % s.queue.size()] = batch;
  }
  if (count) {
    s.tail().store(tail + count, std::memory_order_release);
    if (executor_) executor_->notify();
  }
  return count;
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
      batch.request_count() > s.requests.size() - s.active || !batch.ready())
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
  request.remaining = batch.request_count();
  request.receive_remaining = request.receive_count;
  const auto accept = [&](int result, bool receive, int receive_bytes) {
    check_mpi(result, s.comm);
    if (s.requests[s.active] == MPI_REQUEST_NULL) {
      --request.remaining;
      if (receive) --request.receive_remaining;
    }
    else s.owners[s.active++] = {&batch, receive, receive_bytes, trace::Trace::start()};
  };
  for (const auto& t : request.transfers) {
    auto* request = &s.requests[s.active];
    const bool receive = t.destination != nullptr;
    const auto start=s.profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
    const auto result=receive
        ? MPI_Irecv(t.destination, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, request)
        : MPI_Isend(t.source, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, request);
    if(s.profile_enabled) {
      s.post_calls.fetch_add(1,std::memory_order_relaxed);
      s.post_ns.fetch_add(elapsed(start),std::memory_order_relaxed);
      if(*request==MPI_REQUEST_NULL) s.completed_requests.fetch_add(1,std::memory_order_relaxed);
    }
    accept(result, receive, receive ? static_cast<int>(t.bytes) : -1);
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
    if (batch.request_count() > s.requests.size() - s.active) break;
    posted += batch.request_count();
    post(batch);
    ++head;
    progressed = true;
  }
  if (progressed) {
    s.head().store(head, std::memory_order_release);
    if (executor_ && executor_->dedicated()) s.head().notify_one();
  }
  if (!s.active) return {progressed, head != tail};

  int completed = 0;
  const auto start=s.profile_enabled ? ProfileClock::now() : ProfileClock::time_point{};
  const auto result=MPI_Testsome(int(s.active), s.requests.data(), &completed,s.indices.data(),s.statuses.data());
  if(s.profile_enabled) {
    s.poll_calls.fetch_add(1,std::memory_order_relaxed);
    s.poll_ns.fetch_add(elapsed(start),std::memory_order_relaxed);
    if(completed>0) s.completed_requests.fetch_add(completed,std::memory_order_relaxed);
  }
  check_mpi(result,s.comm);
  if (!completed) return {progressed, true};
  if (completed == MPI_UNDEFINED) check_mpi(MPI_ERR_REQUEST, s.comm);
  const auto observed = trace::Trace::start();
  bool batch_ready = false;
  for (int i = 0; i < completed; ++i) {
    const auto request = s.owners[s.indices[i]];
    if (request.receive && request.receive_bytes >= 0) {
      int bytes = MPI_UNDEFINED;
      check_mpi(MPI_Get_count(&s.statuses[i], MPI_BYTE, &bytes), s.comm);
      if (bytes != request.receive_bytes) check_mpi(MPI_ERR_TRUNCATE, s.comm);
    }
    trace::Trace::record(request.posted, trace::Kind::mpi, "mpi.request", true, observed.ns);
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
  return {true, s.active != 0 || head != tail};
}

} // namespace vecops::comm
