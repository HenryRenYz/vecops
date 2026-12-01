// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/MpiProgress.h"
#include "comm/collective/SdmaProgress.h"

#include <mpi.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace vecops::comm;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void run(MpiProgress& mpi) {
  const int rank = mpi.rank(), size = mpi.size();
  std::int32_t input = rank + 1, reduced = 0;
  auto reduction = mpi.prepare(MpiCollective{
      .operation = MpiOperation::all_reduce, .element = MpiElement::i32,
      .source = &input, .destination = &reduced, .count = 1});
  auto barrier = mpi.prepare(MpiCollective{.operation = MpiOperation::barrier});
  require(mpi.try_submit(*reduction) && mpi.try_submit(*barrier), "MPI collective submission failed");

  std::vector<std::uint8_t> gathered(size*(size + 1)/2);
  std::vector<std::uint8_t> own(rank + 1, static_cast<std::uint8_t>(rank));
  MpiCollective gather{
      .operation = MpiOperation::all_gather_v, .source = own.data(), .destination = gathered.data(),
      .count = rank + 1};
  for (int peer = 0; peer < size; ++peer) {
    gather.receive_offsets.push_back(peer*(peer + 1)/2);
    gather.receive_counts.push_back(peer + 1);
  }
  auto ragged = mpi.prepare(gather);
  require(mpi.try_submit(*ragged), "MPI ragged gather submission failed");
  if (size > 1) {
    std::int32_t from_peer = -1;
    const int prev = (rank + size - 1) % size;
    const std::array messages{
        MpiTransfer{prev, 2, sizeof(from_peer), nullptr, &from_peer},
        MpiTransfer{(rank + 1) % size, 2, sizeof(input), &input}};
    auto batch = mpi.prepare(messages);
    require(mpi.try_submit(*batch), "MPI point-to-point submission failed");
    batch->wait();
    require(batch->receive_ready() && from_peer == prev + 1, "MPI point-to-point payload mismatch");
  }
  reduction->wait();
  barrier->wait();
  ragged->wait();
  require(reduced == size*(size + 1)/2, "MPI AllReduce payload mismatch");
  for (int peer = 0; peer < size; ++peer)
    for (int i = 0; i <= peer; ++i)
      require(gathered[gather.receive_offsets[peer] + i] == peer, "MPI AllGatherv payload mismatch");
}

void relay_broadcast(ProgressExecutor& executor) {
  MpiProgress relay(executor, 8, 8);
  if (relay.size() < 2) return;
  const int rank = relay.rank();
  const int last = relay.size() - 1;
  std::vector<int> domains(relay.size());
  for (int peer = 0; peer < relay.size(); ++peer) domains[peer] = peer % 3;
  std::array<std::byte, 1297> first{};
  std::array<std::byte, 1531> second{};
  auto first_work = relay.prepare_relay_broadcast(first, 0, domains, 128, 2);
  auto second_work = relay.prepare_relay_broadcast(second, last, domains, 97, 3);
  for (unsigned iteration = 1; iteration <= 3; ++iteration) {
    const auto first_value = std::byte(iteration);
    const auto second_value = std::byte(8 + iteration);
    first.fill(rank == 0 ? first_value : std::byte{});
    second.fill(rank == last ? second_value : std::byte{});
    relay.submit(*first_work);
    relay.submit(*second_work);
    second_work->wait();
    first_work->wait();
    require(first_work->receive_ready() && second_work->receive_ready() &&
            std::ranges::all_of(first, [=](auto byte) { return byte == first_value; }) &&
            std::ranges::all_of(second, [=](auto byte) { return byte == second_value; }),
            "MPI broadcast relay reused a live slot or lost a chunk");
  }
}

void mixed(std::shared_ptr<ProgressExecutor> executor) {
  using namespace vecops::memory::model::details;
  using vecops::comm::collective::DmaRegion;
  using vecops::comm::collective::SdmaProgress;

  struct GatedCopy final : SdmaCopy {
    GatedCopy(ProgressExecutor& owner, const MpiBatch& gate) : owner(owner), gate(gate) {}
    int device() const noexcept override { return 0; }
    bool local_controller() const noexcept override { return true; }
    void submit(std::span<const DmaSpan> spans, std::chrono::steady_clock::time_point) noexcept override {
      if (!owner.on_owner() || spans.size() != 1) std::terminate();
      span = spans.front();
      launched.fetch_add(1, std::memory_order_release);
    }
    std::optional<DmaResult> query() noexcept override {
      if (!owner.on_owner()) std::terminate();
      const auto done = completed.load(std::memory_order_relaxed);
      if (done == allowed.load(std::memory_order_acquire) || !gate.ready()) return {};
      std::memcpy(span.destination, span.source, span.bytes);
      completed.store(done + 1, std::memory_order_release);
      return DmaResult::completed;
    }
    ProgressExecutor& owner;
    const MpiBatch& gate;
    std::atomic<unsigned> launched{0}, completed{0}, allowed{0};
    DmaSpan span{};
  };

  MpiProgress mpi(*executor, 16, 8);
  auto barrier = mpi.prepare(MpiCollective{.operation = MpiOperation::barrier});
  auto long_driver = std::make_unique<GatedCopy>(*executor, *barrier);
  auto short_driver = std::make_unique<GatedCopy>(*executor, *barrier);
  auto* long_probe = long_driver.get();
  auto* short_probe = short_driver.get();
  auto long_copy = SdmaProgress::bind(std::move(long_driver), executor);
  auto short_copy = SdmaProgress::bind(std::move(short_driver), executor);
  const std::array<char, 4> source{1, 2, 3, 4};
  std::array<char, 4> target{};
  std::array<char, 4> short_target{};
  const std::array<size_t, 4> offsets{0, 2, 1, 3};
  const std::array<DmaRegion, 1> long_regions{{{target.data(), source.data(), 1, {}, offsets}}};
  const std::array<DmaRegion, 1> short_regions{{{short_target.data(), source.data(), source.size(), {}, {}}}};
  const ProgressExecutor::ReplayScope replay(*executor);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  const auto reach = [&](auto&& predicate, const char* message) {
    while (!predicate()) {
      require(std::chrono::steady_clock::now() < deadline, message);
      if (executor->dedicated()) std::this_thread::yield();
      else executor->poll_between_kernels();
    }
  };
  long_copy->start(long_regions, deadline);
  short_copy->start(short_regions, deadline);
  reach([&] { return long_probe->launched == 1 && short_probe->launched == 1; },
        "each transport must submit its first bounded window");
  mpi.submit(*barrier);
  short_probe->allowed.store(1, std::memory_order_release);
  if (!executor->dedicated())
    require(short_probe->completed == 0, "caller-driven SDMA ran between progress points");
  reach([&] { return short_probe->completed == 1; },
        "a pending SDMA receipt starved MPI or another SDMA source");
  require(barrier->ready() && short_copy->finish() == DmaResult::completed && source == short_target &&
          long_probe->launched == 1 && long_probe->completed == 0, "independent progress corrupted a pending copy");
  for (unsigned window = 1; window <= offsets.size(); ++window) {
    long_probe->allowed.store(window, std::memory_order_release);
    const unsigned expected = std::min(window + 1, static_cast<unsigned>(offsets.size()));
    reach([&] { return long_probe->completed == window && long_probe->launched == expected; },
          "SDMA did not resume at the next bounded window");
  }
  require(long_copy->finish() == DmaResult::completed && target == std::array<char, 4>{1, 3, 2, 4},
          "mixed progress lost or reordered strided spans");
}

} // namespace

int main(int argc, char** argv) {
  const bool dedicated = argc == 2 && std::string_view(argv[1]) == "--dedicated";
  const int required = dedicated ? MPI_THREAD_SERIALIZED : MPI_THREAD_FUNNELED;
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, required, &provided) != MPI_SUCCESS) return 1;
  try {
    require(provided >= required, "MPI thread support is insufficient");
    int rank = -1, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    auto executor = std::make_shared<ProgressExecutor>(
        ProgressExecutor::Options{dedicated ? sched_getcpu() : -1, 1, 0});
    {
      MpiProgress progress(*executor, 16, 8);
      run(progress);
    }
    {
      std::vector<int> members;
      for (int peer = size - 1; peer >= 0; --peer)
        if (peer % 2 == rank % 2) members.push_back(peer);
      MpiProgress subgroup(*executor, members, 17, 16, 8);
      run(subgroup);
    }
    relay_broadcast(*executor);
    mixed(executor);
    executor->pause_after_drain();
    MPI_Barrier(MPI_COMM_WORLD);
    executor->resume();
    if (rank == 0)
      std::printf("MPI executor %s: %d ranks passed\n", dedicated ? "dedicated" : "caller", size);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
