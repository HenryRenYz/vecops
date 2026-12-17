// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/comm/Progress.h"
#include "vecops/runtime/detail/AtomicWait.h"
#include "comm/collective/SdmaProgress.h"
#include "comm/collective/CopyBatch.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <latch>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

using vecops::comm::ProgressExecutor;
using vecops::comm::ProgressResult;
using vecops::comm::ProgressSource;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Batch final : ProgressSource {
  explicit Batch(std::atomic<unsigned>& progress) : progress_(progress) {}
  std::atomic<unsigned> input{0};
  vecops::runtime::detail::AtomicWait32 output{0};
  std::atomic<unsigned>& progress_;

  ProgressResult advance(std::size_t budget) noexcept override {
    const auto count = input.load(std::memory_order_acquire);
    const auto done = output.load(std::memory_order_relaxed);
    const auto part = std::min<std::size_t>(count - done, budget);
    if (part) {
      progress_.fetch_add(1, std::memory_order_relaxed);
      output.store(done + part, std::memory_order_release);
      output.notify_all();
    }
    return {part > 0, done + part != count};
  }
};

void wait_finished(Batch& batch, unsigned count) {
  auto observed = batch.output.load(std::memory_order_acquire);
  while (observed != count) {
    batch.output.wait(observed, std::memory_order_acquire);
    observed = batch.output.load(std::memory_order_acquire);
  }
}

void caller_driven() {
  ProgressExecutor executor({-1, 3, 0});
  std::atomic<unsigned> visits{0};
  Batch a(visits), b(visits);
  executor.attach(a);
  executor.attach(b);
  require(!executor.progress_once().progressed && executor.source_progress_epoch() == 0,
          "idle visits must preserve the progress epoch");
  a.input.store(30);
  b.input.store(2);
  const auto one = executor.progress_once();
  require(one.progressed && one.pending && a.output.load() == 3 && b.output.load() == 2,
          "a long source must leave another source room in the same visit");
  require(executor.source_progress_epoch() == 2, "each advancing source must publish its progress");
  executor.pause_after_drain();
  require(a.output.load() == 30, "handoff must drain the previous owner");
  a.input.store(31);
  const auto drained=executor.source_progress_epoch();
  require(!executor.progress_once().progressed && a.output.load() == 30, "paused owner advanced a transport");
  require(executor.source_progress_epoch() == drained, "paused visits must preserve the progress epoch");
  executor.resume();
  require(executor.progress_once().progressed && a.output.load() == 31, "owner did not resume");
  bool rejected = false;
  std::thread probe([&] {
    try { executor.progress_once(); }
    catch (const std::logic_error&) { rejected = true; }
  });
  probe.join();
  require(rejected, "a second caller acquired the caller-driven transport");
  executor.detach(a);
  executor.detach(b);
}

struct MockDma final : vecops::memory::model::details::SdmaCopy {
  using DmaResult = vecops::memory::model::details::DmaResult;
  using DmaSpan = vecops::memory::model::details::DmaSpan;
  std::vector<std::size_t> submissions;
  std::vector<DmaSpan> recorded;
  DmaResult final = DmaResult::completed;
  unsigned queries = 0;
  MockDma() { submissions.reserve(4); recorded.reserve(16); }
  int device() const noexcept override { return 1; }
  bool local_controller() const noexcept override { return true; }
  void submit(std::span<const DmaSpan> spans, std::chrono::steady_clock::time_point) noexcept override {
    submissions.push_back(spans.size());
    recorded.insert(recorded.end(), spans.begin(), spans.end());
    queries = 0;
  }
  std::optional<DmaResult> query() noexcept override {
    if (queries++ == 0) return {};
    return final;
  }
};

void caller_notification_after_drain() {
  ProgressExecutor executor({-1, 3, 0});
  struct Arrival final : ProgressSource {
    explicit Arrival(ProgressExecutor& owner): owner(owner) {}
    ProgressExecutor& owner;
    std::latch sampled{1}, published{1};
    std::atomic<bool> queued{false};
    bool interrupt=false, wrong_thread=false;
    unsigned visits=0, completed=0;

    ProgressResult advance(std::size_t) noexcept override {
      wrong_thread |= !owner.on_owner();
      ++visits;
      const auto work=queued.exchange(false,std::memory_order_acq_rel);
      if (interrupt) {
        interrupt=false;
        sampled.count_down();
        published.wait();
      }
      completed+=work;
      return {.progressed=work,.pending=false};
    }
  } source(executor);
  executor.attach(source);
  require(!executor.progress_once().pending,"empty transport did not drain");
  source.queued.store(true,std::memory_order_release);
  executor.notify();
  executor.poll_between_kernels();
  require(source.completed==1,"kernel boundary ignored a notification after drain");
  const auto idle=source.visits;
  executor.poll_between_kernels();
  require(source.visits==idle,"drained caller visited transports without a notification");

  source.interrupt=true;
  bool rejected=false;
  std::jthread producer([&] {
    source.sampled.wait();
    source.queued.store(true,std::memory_order_release);
    executor.notify();
    try {executor.poll_between_kernels();}
    catch (const std::logic_error&) {rejected=true;}
    source.published.count_down();
  });
  require(!executor.progress_once().pending,"a late notification changed the sampled request result");
  producer.join();
  require(rejected,"kernel-boundary transport poll ran on a nonowner");
  executor.poll_between_kernels();
  require(source.completed==2,"a notification during progress was incorrectly acknowledged");
  require(!source.wrong_thread,"a calling-thread progress source ran on a different owner");

  executor.pause_after_drain();
  source.queued.store(true,std::memory_order_release);
  executor.notify();
  executor.poll_between_kernels();
  require(source.completed==2,"paused progress consumed another transfer");
  executor.resume();
  executor.poll_between_kernels();
  require(source.completed==3,"a poll while paused discarded a notification");
  executor.detach(source);
}

void sdma_batches() {
  using vecops::comm::collective::DmaRegion;
  using vecops::comm::collective::SdmaProgress;
  using DmaResult = vecops::memory::model::details::DmaResult;
  auto executor = std::make_shared<ProgressExecutor>(ProgressExecutor::Options{-1, 3, 0});
  auto driver = std::make_unique<MockDma>();
  auto* probe = driver.get();
  auto dma = SdmaProgress::bind(std::move(driver), executor);
  std::atomic<unsigned> visits{0};
  Batch peer(visits);
  executor->attach(peer);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  char input[32]{}, output[32]{};
  const std::array<std::size_t,8> offsets{0,2,4,6,1,3,5,7};
  const std::array regions{DmaRegion{output,input,1,{},offsets}};
  dma->start(regions, deadline);
  require(probe->submissions == std::vector<std::size_t>{3}, "caller start waited or exceeded its quota");
  peer.input = 1;
  executor->poll_between_kernels();
  require(peer.output.load() == 1, "pending DMA receipt prevented progress on a separate source");
  require(dma->finish() == DmaResult::completed &&
          probe->submissions == std::vector<std::size_t>{3, 3, 2}, "SDMA cursor lost an input span");
  for (std::size_t row=0;row<offsets.size();++row)
    require(probe->recorded[row].source==input+row && probe->recorded[row].destination==output+offsets[row],
            "strided DMA used the wrong row order");
  probe->submissions.clear();
  probe->final = DmaResult::unsafe;
  dma->start(regions, deadline);
  auto later = dma->prepare();
  auto descriptors = std::make_shared<std::array<DmaRegion, 1>>(regions);
  require(dma->try_submit(later, *descriptors, deadline, descriptors),
          "a second batch could not wait behind the active receipt");
  require(dma->finish() == DmaResult::unsafe && probe->submissions.size() == 1,
          "uncertain completion advanced the DMA cursor or allowed fallback");
  require(dma->finish(*later) == DmaResult::unavailable && probe->submissions.size() == 1,
          "an uncertified channel started a later batch");
  executor->detach(peer);
}

void sdma_geometry() {
  using vecops::comm::Layout;
  using vecops::comm::collective::CopyShape;
  const vecops::comm::Options options;
  const auto line = static_cast<int64_t>(vecops::platform::isolation().line_bytes);
  const Layout strided{{2,2,2,2,line},{32*line,4*line,16*line,2*line,1},1};
  constexpr size_t row_limit=16;
  const CopyShape qualified(strided, options, row_limit);
  require(qualified.dma_rows && qualified.run == static_cast<size_t>(line) &&
          qualified.dma_offsets.size() == row_limit && qualified.dma_offsets[1] == static_cast<size_t>(2*line),
          "nonmonotonic, disjoint five-dimensional rows must retain their offsets");
  auto overlap = strided;
  overlap.strides[0] = overlap.strides[1];
  require(!CopyShape(overlap, options, row_limit).dma_rows, "overlapping device destination rows qualified");
  auto unaligned = strided;
  unaligned.strides[0] += 1;
  require(!CopyShape(unaligned, options, row_limit).dma_rows, "a nonaligned row qualified for concurrent writes");
}

void sdma_queued(int cpu) {
  using vecops::comm::collective::DmaRegion;
  using vecops::comm::collective::SdmaProgress;
  using namespace vecops::memory::model::details;
  struct Gate final : SdmaCopy {
    explicit Gate(ProgressExecutor& owner) : executor(owner) {}
    int device() const noexcept override { return 0; }
    bool local_controller() const noexcept override { return true; }
    void submit(std::span<const DmaSpan> spans, std::chrono::steady_clock::time_point) noexcept override {
      if (!executor.on_owner() || spans.size() != 1) std::terminate();
      span = spans.front();
      ++issued;
    }
    std::optional<DmaResult> query() noexcept override {
      if (!executor.on_owner()) std::terminate();
      if (issued > permits.load(std::memory_order_acquire)) return {};
      std::memcpy(span.destination, span.source, span.bytes);
      copied.store(issued, std::memory_order_release);
      return DmaResult::completed;
    }
    ProgressExecutor& executor;
    unsigned issued = 0;
    std::atomic<unsigned> permits{0}, copied{0};
    DmaSpan span{};
  };
  struct Storage {
    std::array<char, 6> source{1, 2, 3, 4, 5, 6};
    std::array<char, 6> destination{};
    const std::array<size_t, 2> send{1, 5}, receive{4, 2};
    const std::array<DmaRegion, 1> regions{{{destination.data(), source.data(), 1, send, receive}}};
  };

  auto executor = std::make_shared<ProgressExecutor>(ProgressExecutor::Options{cpu, 1, 0});
  auto driver = std::make_unique<Gate>(*executor);
  auto* probe = driver.get();
  auto device = SdmaProgress::bind(std::move(driver), executor);
  auto first = device->prepare(), second = device->prepare(), expired = device->prepare();
  auto a = std::make_shared<Storage>(), b = std::make_shared<Storage>(), c = std::make_shared<Storage>();
  b->source[5] = 17;
  std::weak_ptr<Storage> a_lifetime = a, b_lifetime = b;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  const ProgressExecutor::ReplayScope replay(*executor);
  auto invalid = a->regions;
  invalid[0].destination_offsets = invalid[0].destination_offsets.first(1);
  require(!device->try_submit(first, invalid, deadline, a), "mismatched row descriptor was accepted");
  require(device->try_submit(first, a->regions, deadline, a) &&
          device->try_submit(second, b->regions, deadline, b), "valid SDMA submissions did not queue");
  require(device->try_submit(expired, c->regions, std::chrono::steady_clock::time_point{}, c),
          "expired request could not enter the controlled test queue");
  require(!device->try_submit(first, a->regions, deadline, a), "a pending batch was reused");
  a.reset();
  b.reset();
  require(!a_lifetime.expired() && !b_lifetime.expired(), "queued transfer did not retain range ownership");
  probe->permits.store(2, std::memory_order_release);
  while (!first->ready()) {
    require(std::chrono::steady_clock::now() < deadline, "first queued transfer was starved");
    if (executor->dedicated()) std::this_thread::yield();
    else executor->poll_between_kernels();
  }
  require(!second->ready() && !expired->ready(), "a later receipt completed out of order");
  require(a_lifetime.lock()->destination == std::array<char, 6>{0, 0, 6, 0, 2, 0},
          "first transfer did not honor both layouts");
  require(device->finish(*first) == DmaResult::completed && a_lifetime.expired(),
          "successful retirement did not release backing");
  probe->permits.store(4, std::memory_order_release);
  while (!second->ready()) {
    require(std::chrono::steady_clock::now() < deadline, "second queued transfer was starved");
    if (executor->dedicated()) std::this_thread::yield();
    else executor->poll_between_kernels();
  }
  require(b_lifetime.lock()->destination == std::array<char, 6>{0, 0, 17, 0, 2, 0},
          "later transfer used stale geometry or pointers");
  require(device->finish(*second) == DmaResult::completed && b_lifetime.expired(),
          "second successful retirement did not release backing");
  require(device->finish(*expired) == DmaResult::unavailable && probe->copied == 4 &&
          c->destination == std::array<char, 6>{}, "an expired queued transfer touched the device");
  for (unsigned i = 0; i < 40; ++i) {
    c->destination.fill(0);
    require(device->try_submit(first, c->regions, deadline, c), "a retired queue entry could not be reused");
    probe->permits.store(6 + i * 2, std::memory_order_release);
    require(device->finish(*first) == DmaResult::completed &&
            c->destination == std::array<char, 6>{0, 0, 6, 0, 2, 0}, "queue wrap lost a descriptor");
  }
}

#if defined(__linux__)
void dedicated() {
  const int cpu = sched_getcpu();
  require(cpu >= 0, "failed to discover a granted CPU");
  ProgressExecutor executor({cpu, 5, 0});
  std::atomic<unsigned> visits{0};
  Batch a(visits), b(visits);
  executor.attach(a);
  executor.attach(b);
  executor.on_owner_thread([&] {
    require(executor.on_owner() && sched_getcpu() == cpu, "wrong communication owner or CPU");
  });
  bool propagated = false;
  try { executor.on_owner_thread([] { throw std::runtime_error("owner error"); }); }
  catch (const std::runtime_error&) { propagated = true; }
  require(propagated, "owner exception did not reach caller");

  for (unsigned i = 1; i <= 64; ++i) {
    a.input.store(10 * i, std::memory_order_release);
    b.input.store(i, std::memory_order_release);
    executor.notify();
    wait_finished(b, i);
    wait_finished(a, 10 * i);
  }

  struct IdleSource final : ProgressSource {
    unsigned visits = 0;
    ProgressResult advance(std::size_t) noexcept override {
      ++visits;
      return {};
    }
  } idle;
  executor.attach(idle);
  unsigned before = 0, after = 0;
  {
    ProgressExecutor::ReplayScope replay(executor);
    executor.on_owner_thread([&] { before = idle.visits; });
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    executor.on_owner_thread([&] { after = idle.visits; });
    a.input.store(650, std::memory_order_release);
    executor.notify();
    wait_finished(a, 650);
  }
  executor.detach(idle);
  require(after > before && after <= before + 3, "replay rescanned idle transports without a notification");

  executor.pause_after_drain();
  {
    ProgressExecutor::ReplayScope replay(executor);
    ProgressExecutor::ReplayScope nested(executor);
    b.input.store(65, std::memory_order_release);
    executor.notify();
    executor.on_owner_thread([&] { require(b.output.load() == 64, "paused worker used the transport"); });
    executor.resume();
    wait_finished(b, 65);
  }
  executor.detach(a);
  executor.detach(b);
}
#endif

} // namespace

int main() {
  using namespace vecops::memory::model::details;
  static_assert(!dma_receipt_result(2, 2, true, DmaQuery::pending, false));
  static_assert(dma_receipt_result(2, 2, true, DmaQuery::completed, true) == DmaResult::unavailable);
  static_assert(dma_receipt_result(2, 2, false, DmaQuery::completed, true) == DmaResult::completed);
  static_assert(dma_receipt_result(2, 1, false, DmaQuery::completed, false) == DmaResult::unsafe);
  static_assert(dma_receipt_result(2, 2, false, DmaQuery::failed, false) == DmaResult::unsafe);
  static_assert(dma_receipt_result(2, 2, false, DmaQuery::pending, true) == DmaResult::unsafe);
  caller_driven();
  caller_notification_after_drain();
  sdma_batches();
  sdma_geometry();
  sdma_queued(-1);
#if defined(__linux__)
  dedicated();
  sdma_queued(sched_getcpu());
#endif
}
