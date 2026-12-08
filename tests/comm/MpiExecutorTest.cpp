// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/MpiProgress.h"
#include "comm/collective/SdmaProgress.h"

#include <mpi.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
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

std::unique_ptr<MpiBatch> ring(MpiProgress& mpi,int tag,const int& send,int& receive) {
  const auto previous=(mpi.rank()+mpi.size()-1)%mpi.size();
  const auto next=(mpi.rank()+1)%mpi.size();
  const std::array messages{
      MpiTransfer{previous,tag,sizeof(receive),nullptr,&receive},
      MpiTransfer{next,tag,sizeof(send),&send}};
  return mpi.prepare(messages);
}

void run(MpiProgress& mpi) {
  if (mpi.size()<2) return;
  const int send=mpi.rank()+1;
  int receive=-1;
  auto request=ring(mpi,2,send,receive);
  mpi.submit(*request);
  request->wait();
  const auto previous=(mpi.rank()+mpi.size()-1)%mpi.size();
  require(request->receive_ready() && receive==previous+1,"MPI point-to-point payload mismatch");
}

void dedicated_waiters(ProgressExecutor& executor) {
  MpiProgress mpi(executor,1,2);
  if (mpi.size()<2) return;
  const int send=mpi.rank();
  int first_result=-1,second_result=-1;
  auto first=ring(mpi,3,send,first_result);
  auto second=ring(mpi,4,send,second_result);

  executor.pause_after_drain();
  require(mpi.try_submit(*first) && !mpi.try_submit(*second),
          "paused MPI queue did not apply backpressure");
  {
    std::jthread resume([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      executor.resume();
    });
    mpi.submit(*second);
  }
  first->wait();
  second->wait();

  // Publish just one completion while two readers are waiting on the engine.
  executor.pause_after_drain();
  require(mpi.try_submit(*first), "MPI batch could not be reused");
  std::atomic<unsigned> entered{0};
  const auto wait = [&] {
    entered.fetch_add(1, std::memory_order_release);
    first->wait();
  };
  std::jthread reader_one(wait);
  std::jthread reader_two(wait);
  while (entered.load(std::memory_order_acquire) != 2) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  executor.resume();
  reader_one.join();
  reader_two.join();
  require(first->ready(), "MPI readers returned before completion");
}

void ingress_wave(ProgressExecutor& executor) {
  MpiProgress mpi(executor,2,4);
  if (mpi.size()<2) return;
  const auto previous=(mpi.rank()+mpi.size()-1)%mpi.size();
  const std::array sent{mpi.rank(),mpi.rank()+100,mpi.rank()+200};
  std::array received{-1,-1,-1};
  auto first=ring(mpi,5,sent[0],received[0]);
  auto second=ring(mpi,5,sent[1],received[1]);
  auto deferred=ring(mpi,5,sent[2],received[2]);
  const std::array batches{first.get(),second.get(),deferred.get()};

  executor.pause_after_drain();
  require(mpi.submission_slots()==2 && mpi.try_submit_prefix(batches)==2 &&
          mpi.submission_slots()==0,"MPI wave did not respect the ingress window");
  require(!first->ready() && !second->ready() && deferred->ready(),
          "MPI wave changed the completion of an unadmitted batch");
  executor.resume();
  first->wait();
  second->wait();
  require(received[0]==previous && received[1]==previous+100,
          "MPI wave changed matching order for one peer and tag");
  mpi.submit(*deferred);
  deferred->wait();
  require(received[2]==previous+200,"single MPI submission did not progress after a wave");
}

void independent_wave_receipts(ProgressExecutor& executor) {
  MpiProgress mpi(executor,2,4);
  if (mpi.size()<2 || mpi.rank()>1) return;
  const int peer=1-mpi.rank(), sent=mpi.rank();
  int received=-1, held=-1;
  const std::array started{
      MpiTransfer{peer,9,sizeof(received),nullptr,&received},
      MpiTransfer{peer,9,sizeof(sent),&sent}};
  const MpiTransfer deferred{peer,mpi.rank()==0 ? 10 : 11,sizeof(held),nullptr,&held};
  auto first=mpi.prepare(started);
  auto second=mpi.prepare(std::span(&deferred,1));
  const std::array batches{first.get(),second.get()};
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
  require(mpi.try_submit_prefix(batches)==2 && first->wait_until(deadline) && received==peer,
          "first MPI completion waited for an independent unpaired receive");
  if (mpi.rank()==0) {
    require(!second->ready(),"deferred receive prematurely completed");
    const MpiTransfer release{peer,11,sizeof(sent),&sent,nullptr};
    auto signal=mpi.prepare(std::span(&release,1));
    mpi.submit(*signal);
    require(signal->wait_until(deadline),"MPI wave release did not reach peer");
  } else {
    require(second->wait_until(deadline),"MPI wave did not receive release");
    const MpiTransfer finish{peer,10,sizeof(sent),&sent,nullptr};
    auto signal=mpi.prepare(std::span(&finish,1));
    mpi.submit(*signal);
    require(signal->wait_until(deadline),"MPI wave response did not reach peer");
  }
  require(second->wait_until(deadline) && held==peer,"independent MPI receive returned the wrong result");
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

  MpiProgress mpi(*executor,16,8);
  if (mpi.size()<2) return;
  int send=mpi.rank(), receive=-1;
  auto barrier=ring(mpi,6,send,receive);
  auto long_driver = std::make_unique<GatedCopy>(*executor, *barrier);
  auto short_driver = std::make_unique<GatedCopy>(*executor, *barrier);
  auto* long_probe = long_driver.get();
  auto* short_probe = short_driver.get();
  auto long_copy = SdmaProgress::bind(std::move(long_driver), executor);
  auto short_copy = SdmaProgress::bind(std::move(short_driver), executor);
  const std::array<char, 4> source{1, 2, 3, 4};
  std::array<char, 4> target{};
  auto short_target = std::make_shared<std::array<char, 4>>();
  auto short_batch = short_copy->prepare();
  const std::array<size_t, 4> offsets{0, 2, 1, 3};
  const std::array<DmaRegion, 1> long_regions{{{target.data(), source.data(), 1, {}, offsets}}};
  const std::array<DmaRegion, 1> short_regions{{{short_target->data(), source.data(), source.size(), {}, {}}}};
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
  require(short_copy->try_submit(short_batch, short_regions, deadline, short_target),
          "independent SDMA batch could not enqueue");
  if (!executor->dedicated())
    require(short_probe->launched == 0, "async SDMA admission pumped the caller-driven executor inline");
  reach([&] { return long_probe->launched == 1 && short_probe->launched == 1; },
        "each transport must submit its first bounded window");
  mpi.submit(*barrier);
  short_probe->allowed.store(1, std::memory_order_release);
  if (!executor->dedicated())
    require(short_probe->completed == 0, "caller-driven SDMA ran between progress points");
  reach([&] { return short_probe->completed == 1; },
        "a pending SDMA receipt starved MPI or another SDMA source");
  require(barrier->ready() && short_copy->finish(*short_batch) == DmaResult::completed && source == *short_target &&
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
    ingress_wave(*executor);
    independent_wave_receipts(*executor);
    mixed(executor);
    if (dedicated) dedicated_waiters(*executor);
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
