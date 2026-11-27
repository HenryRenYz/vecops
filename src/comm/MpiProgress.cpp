// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT

#include "vecops/comm/MpiProgress.h"

#include <mpi.h>

#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string_view>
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

struct alignas(64) Cursor {
  std::atomic<size_t> value{0};
};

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

} // namespace

struct MpiProgress::State {
  State(MPI_Comm group, size_t max_batches, size_t max_requests)
      : queue(checked_capacity(max_batches)),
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
    if (active || head.value.load(std::memory_order_relaxed) != tail.value.load(std::memory_order_relaxed))
      check_mpi(MPI_ERR_PENDING, comm);
    check_mpi(MPI_Comm_free(&comm), MPI_COMM_WORLD);
  }

  MPI_Comm comm = MPI_COMM_NULL;
  int rank = 0;
  int size = 0;
  int tag_bound = 0;
  Cursor head;
  Cursor tail;
  alignas(64) std::atomic<uint64_t> completions{0};
  std::vector<MpiBatch*> queue;
  std::vector<MPI_Request> requests;
  std::vector<RequestOwner> owners;
  std::vector<int> indices;
  size_t active = 0;
};

MpiBatch::MpiBatch(const MpiProgress* owner, std::span<const MpiTransfer> transfers)
    : owner_(owner) {
  transfers_.reserve(transfers.size());
  for (const auto& transfer : transfers)
    if (transfer.destination) transfers_.push_back(transfer);
  receive_count_ = transfers_.size();
  for (const auto& transfer : transfers)
    if (transfer.source) transfers_.push_back(transfer);
}

bool MpiBatch::ready() const noexcept {
  return ready_.load(std::memory_order_acquire);
}

bool MpiBatch::receive_ready() const noexcept {
  return receive_ready_.load(std::memory_order_acquire);
}

void MpiBatch::wait() const noexcept {
  owner_->wait(*this);
}

MpiProgress::MpiProgress(size_t max_batches, size_t max_requests)
    : MpiProgress(std::make_unique<State>(MPI_COMM_WORLD, max_batches, max_requests)) {}

MpiProgress::MpiProgress(std::unique_ptr<State> state) : state_(std::move(state)) {}

MpiProgress::~MpiProgress() = default;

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
  auto& completions = state_->completions;
  while (!batch.ready()) {
    const auto observed = completions.load(std::memory_order_acquire);
    if (!batch.ready()) completions.wait(observed, std::memory_order_acquire);
  }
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
  return std::unique_ptr<MpiBatch>(new MpiBatch(this, transfers));
}

bool MpiProgress::try_submit(MpiBatch& batch) noexcept {
  auto& s = *state_;
  if (batch.owner_ != this || !batch.ready()) return false;
  const size_t tail = s.tail.value.load(std::memory_order_relaxed);
  if (tail - s.head.value.load(std::memory_order_acquire) == s.queue.size()) return false;
  batch.receive_ready_.store(batch.receive_count_ == 0, std::memory_order_relaxed);
  batch.ready_.store(false, std::memory_order_relaxed);
  s.queue[tail % s.queue.size()] = &batch;
  s.tail.value.store(tail + 1, std::memory_order_release);
  return true;
}

bool MpiProgress::try_start_on_owner(MpiBatch& batch) noexcept {
  auto& s = *state_;
  if (s.tail.value.load(std::memory_order_acquire) != s.head.value.load(std::memory_order_relaxed) ||
      batch.transfers_.size() > s.requests.size() - s.active || !batch.ready())
    return false;
  batch.receive_ready_.store(batch.receive_count_ == 0, std::memory_order_relaxed);
  batch.ready_.store(false, std::memory_order_relaxed);
  post(batch);
  return true;
}

void MpiProgress::post(MpiBatch& batch) noexcept {
  auto& s = *state_;
  batch.remaining_ = batch.transfers_.size();
  batch.receive_remaining_ = batch.receive_count_;
  for (const auto& t : batch.transfers_) {
    auto& request = s.requests[s.active];
    const int result = t.destination
        ? MPI_Irecv(t.destination, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, &request)
        : MPI_Isend(t.source, int(t.bytes), MPI_BYTE, t.peer, t.tag, s.comm, &request);
    check_mpi(result, s.comm);
    s.owners[s.active++] = {&batch, t.destination != nullptr};
  }
}

bool MpiProgress::progress() noexcept {
  auto& s = *state_;
  bool progressed = false;
  size_t head = s.head.value.load(std::memory_order_relaxed);
  const size_t tail = s.tail.value.load(std::memory_order_acquire);
  while (head != tail) {
    auto& batch = *s.queue[head % s.queue.size()];
    if (batch.transfers_.size() > s.requests.size() - s.active) break;
    post(batch);
    ++head;
    progressed = true;
  }
  if (progressed) s.head.value.store(head, std::memory_order_release);
  if (!s.active) return progressed;

  int completed = 0;
  check_mpi(MPI_Testsome(int(s.active), s.requests.data(), &completed, s.indices.data(),
                        MPI_STATUSES_IGNORE), s.comm);
  if (!completed) return progressed;
  if (completed == MPI_UNDEFINED) check_mpi(MPI_ERR_REQUEST, s.comm);
  bool batch_ready = false;
  for (int i = 0; i < completed; ++i) {
    const auto request = s.owners[s.indices[i]];
    auto& owner = *request.batch;
    if (request.receive && --owner.receive_remaining_ == 0)
      owner.receive_ready_.store(true, std::memory_order_release);
    if (--owner.remaining_ == 0) {
      owner.ready_.store(true, std::memory_order_release);
      batch_ready = true;
    }
  }
  if (batch_ready) {
    s.completions.fetch_add(1, std::memory_order_release);
    s.completions.notify_all();
  }
  size_t active = 0;
  for (size_t i = 0; i < s.active; ++i) {
    if (s.requests[i] == MPI_REQUEST_NULL) continue;
    s.requests[active] = s.requests[i];
    s.owners[active++] = s.owners[i];
  }
  s.active = active;
  return true;
}

} // namespace vecops::comm
