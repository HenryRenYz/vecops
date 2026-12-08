// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/comm/Progress.h"
#include "vecops/memory/details/LinuxSdmaCopy.h"
#include "vecops/comm/details/PhaseTrace.h"
#include "vecops/platform/Isolation.h"
#include "vecops/runtime/detail/AtomicWait.h"
#include "vecops/runtime/detail/ControlSlots.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <utility>

namespace vecops::comm {
namespace [[gnu::visibility("hidden")]] collective {

/** Logical rows with independently prepared offsets. An empty offset list
 * denotes compact rows. If both lists are present they have the same length.
 */
struct DmaRegion {
  char* destination;
  const char* source;
  std::size_t row_bytes;
  std::span<const std::size_t> source_offsets;
  std::span<const std::size_t> destination_offsets;

  [[nodiscard]] std::size_t rows() const noexcept {
    return std::max<std::size_t>({1, source_offsets.size(), destination_offsets.size()});
  }
  [[nodiscard]] memory::model::details::DmaSpan row(std::size_t ordinal) const noexcept {
    const auto packed = ordinal * row_bytes;
    return {destination + (destination_offsets.empty() ? packed : destination_offsets[ordinal]),
            source + (source_offsets.empty() ? packed : source_offsets[ordinal]),
            static_cast<uint32_t>(row_bytes)};
  }
};

/** One device channel with a bounded queue and one active SDK receipt.
 * A single producer submits and retires batches. Only the progress owner
 * accesses the SDK channel and the active descriptor cursor.
 */
class SdmaProgress final : public ProgressSource {
  using Clock = std::chrono::steady_clock;
  using DmaResult = memory::model::details::DmaResult;
  using DmaSpan = memory::model::details::DmaSpan;
  using Driver = memory::model::details::SdmaCopy;
  enum class Status { idle, pending, completed, unavailable, unsafe };
  using BatchStatus = runtime::detail::AtomicWaitEnum32<Status>;

public:
  class Batch {
  public:
    [[nodiscard]] bool ready() noexcept {
      const auto value = status().load(std::memory_order_acquire);
      return value != Status::idle && value != Status::pending;
    }

    ~Batch() {
      const auto value = status().load(std::memory_order_acquire);
      if (value == Status::pending || (value == Status::unsafe && lifetime_))
        std::terminate();
    }

  private:
    friend class SdmaProgress;
    explicit Batch(const SdmaProgress* channel)
        : channel_(channel), control_(platform::isolation().inter_numa) {
      status().store(Status::idle, std::memory_order_relaxed);
    }

    BatchStatus& status() noexcept { return control_.get<0>(); }

    const SdmaProgress* channel_;
    runtime::detail::ControlSlots<BatchStatus> control_;
    std::span<const DmaRegion> regions_;
    Clock::time_point deadline_;
    std::shared_ptr<void> lifetime_;
  };

  static std::unique_ptr<SdmaProgress> open(int rank, std::span<const std::string> devices,
                                           std::shared_ptr<ProgressExecutor> executor) {
    auto driver = memory::model::details::open_local_sdma(rank, devices);
    if (!driver) return {};
    if (executor && executor->dedicated()) {
      bool local = false;
      executor->on_owner_thread([&] { local = driver->local_controller(); });
      if (!local) return {};
    }
    return bind(std::move(driver), std::move(executor));
  }

  static std::unique_ptr<SdmaProgress> bind(std::unique_ptr<Driver> driver,
                                           std::shared_ptr<ProgressExecutor> executor) {
    auto source = std::unique_ptr<SdmaProgress>(new SdmaProgress(std::move(driver), std::move(executor)));
    if (source->executor_) {
      source->executor_->attach(*source);
      source->registered_ = true;
    }
    return source;
  }

  ~SdmaProgress() override {
    if (registered_) executor_->detach(*this);
    if (active_ || head().load(std::memory_order_relaxed) != tail().load(std::memory_order_relaxed))
      std::terminate();
  }

  int device() const noexcept { return driver_->device(); }

  [[nodiscard]] std::size_t launch_window() const noexcept {
    if (!executor_) return caller_batch;
    if (executor_->dedicated()) return SIZE_MAX;
    return std::min(max_batch, executor_->submit_budget());
  }

  [[nodiscard]] std::shared_ptr<Batch> prepare() const {
    return std::shared_ptr<Batch>(new Batch(this));
  }

  /** Enqueue without waiting for channel capacity or visiting attached sources.
   * The caller-driven executor advances at its next progress point. lifetime
   * owns the descriptor views and backing ranges until finish.
   * An unsafe result retains lifetime until the process stops.
   */
  [[nodiscard]] bool try_submit(const std::shared_ptr<Batch>& batch, std::span<const DmaRegion> regions,
                                Clock::time_point deadline, std::shared_ptr<void> lifetime) noexcept {
    if (!lifetime || std::any_of(regions.begin(), regions.end(), [](const DmaRegion& region) {
          return !region.destination || !region.source || !region.row_bytes || region.row_bytes > UINT32_MAX ||
              (!region.source_offsets.empty() && !region.destination_offsets.empty() &&
               region.source_offsets.size() != region.destination_offsets.size());
        })) return false;
    return enqueue(batch, regions, deadline, std::move(lifetime), false);
  }

  void start(std::span<const DmaRegion> regions, Clock::time_point deadline) noexcept {
    if (!enqueue(synchronous_, regions, deadline, {}, true)) std::terminate();
  }

  DmaResult finish() noexcept { return finish(*synchronous_); }

  DmaResult finish(Batch& batch) noexcept {
    if (batch.channel_ != this) std::terminate();
    auto& status = batch.status();
    auto value = status.load(std::memory_order_acquire);
    const detail::phase_trace::Scope timing(detail::phase_trace::Kind::wait, "sdma.wait",
                                            value == Status::pending);
    while (value == Status::pending) {
      if (executor_ && executor_->dedicated()) status.wait(value, std::memory_order_acquire);
      else drive();
      value = status.load(std::memory_order_acquire);
    }
    if (value == Status::idle) std::terminate();
    if (value != Status::unsafe || !batch.lifetime_) {
      batch.lifetime_.reset();
      status.store(Status::idle, std::memory_order_relaxed);
    }
    switch (value) {
    case Status::completed: return DmaResult::completed;
    case Status::unavailable: return DmaResult::unavailable;
    case Status::unsafe: return DmaResult::unsafe;
    default: std::terminate();
    }
  }

  ProgressResult advance(std::size_t budget) noexcept override {
    if (!active_ && !pop()) return {};
    if (unsafe_channel_) return publish(Status::unavailable);
    bool progressed = false;
    if (inflight_) {
      const auto result = driver_->query();
      if (!result) return {false, true};
      detail::phase_trace::Trace::record(submitted_, detail::phase_trace::Kind::sdma, "sdma.batch",
                                          *result == DmaResult::completed);
      if (*result == DmaResult::unsafe) {
        unsafe_channel_ = true;
        return publish(Status::unsafe);
      }
      if (*result == DmaResult::unavailable) return publish(Status::unavailable);
      inflight_ = false;
      progressed = true;
    }
    const auto regions = active_->regions_;
    const auto deadline = active_->deadline_;
    if (region_ == regions.size()) return publish(Status::completed);
    // Between receipts the destination can safely fall back to CPU. It
    // remains unpublished, even if earlier chunks finished on the device.
    if (Clock::now() >= deadline) return publish(Status::unavailable);
    const auto limit = std::min(budget, max_batch);
    if (!limit) return {progressed, true};
    std::size_t count = 0;
    while (count < limit && region_ < regions.size()) {
      const auto& region = regions[region_];
      spans_[count++] = region.row(row_++);
      if (row_ == region.rows()) {
        ++region_;
        row_ = 0;
      }
    }
    driver_->submit(std::span<const DmaSpan>(spans_.data(), count), deadline);
    submitted_ = detail::phase_trace::Trace::start();
    inflight_ = true;
    return {true, true};
  }

private:
  static constexpr std::size_t max_batch = 256;
  static constexpr std::size_t caller_batch = 64;
  static constexpr std::size_t max_queued = 32;
  SdmaProgress(std::unique_ptr<Driver> driver, std::shared_ptr<ProgressExecutor> executor)
      : driver_(std::move(driver)), executor_(std::move(executor)),
        control_(platform::isolation().inter_numa), synchronous_(prepare()) {}

  std::atomic<std::size_t>& head() noexcept { return control_.get<0>(); }
  std::atomic<std::size_t>& tail() noexcept { return control_.get<1>(); }

  bool enqueue(const std::shared_ptr<Batch>& batch, std::span<const DmaRegion> regions,
               Clock::time_point deadline, std::shared_ptr<void> lifetime,
               bool synchronous) noexcept {
    if (!batch || batch->channel_ != this || regions.empty() ||
        batch->status().load(std::memory_order_acquire) != Status::idle)
      return false;
    const auto index = tail().load(std::memory_order_relaxed);
    if (index - head().load(std::memory_order_acquire) == max_queued) return false;
    batch->regions_ = regions;
    batch->deadline_ = deadline;
    batch->lifetime_ = std::move(lifetime);
    batch->status().store(Status::pending, std::memory_order_relaxed);
    queue_[index % max_queued] = batch;
    tail().store(index + 1, std::memory_order_release);
    if (executor_) executor_->notify();
    if (!executor_ || (synchronous && !executor_->dedicated())) drive();
    return true;
  }

  bool pop() noexcept {
    const auto index = head().load(std::memory_order_relaxed);
    if (index == tail().load(std::memory_order_acquire)) return false;
    active_ = std::move(queue_[index % max_queued]);
    head().store(index + 1, std::memory_order_release);
    region_ = row_ = 0;
    inflight_ = false;
    return true;
  }

  void drive() noexcept {
    if (executor_) executor_->progress_once();
    else advance(caller_batch);
  }

  ProgressResult publish(Status value) noexcept {
    auto completed = std::move(active_);
    auto& status = completed->status();
    status.store(value, std::memory_order_release);
    if (executor_ && executor_->dedicated()) status.notify_one();
    return {true, head().load(std::memory_order_relaxed) != tail().load(std::memory_order_acquire)};
  }

  std::unique_ptr<Driver> driver_;
  std::shared_ptr<ProgressExecutor> executor_;
  runtime::detail::ControlSlots<std::atomic<std::size_t>, std::atomic<std::size_t>> control_;
  std::array<std::shared_ptr<Batch>, max_queued> queue_{};
  std::shared_ptr<Batch> synchronous_;
  std::shared_ptr<Batch> active_;
  std::array<DmaSpan, max_batch> spans_{};
  std::size_t region_ = 0;
  std::size_t row_ = 0;
  detail::phase_trace::Stamp submitted_;
  bool inflight_ = false;
  bool unsafe_channel_ = false;
  bool registered_ = false;
};

} // namespace collective
} // namespace vecops::comm
