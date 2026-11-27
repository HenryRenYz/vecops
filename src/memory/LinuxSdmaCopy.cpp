// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/memory/details/LinuxSdmaCopy.h"
#ifdef VECOPS_RUNTIME_HAVE_SDMA
#include <mdk_sdma.h>
#include "vecops/memory/LinuxDiscovery.h"
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <sched.h>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>
#endif

namespace vecops::memory::model::details {
#ifdef VECOPS_RUNTIME_HAVE_SDMA
namespace {
class SdkCopy final : public SdmaCopy {
  using Clock = std::chrono::steady_clock;
  void* library_ = nullptr;
  int device_ = -1, fd_ = -1;
  void* channel_ = nullptr;
  std::uint32_t pasid_ = 0;
  std::vector<sdma_sqe_task_t> tasks_;
  Clock::time_point deadline_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::jthread worker_;
  bool initialized_ = false, ready_ = false, pending_ = false;
  DmaResult result_ = DmaResult::unavailable;
#define SDK(name) decltype(&::name) name##_ = nullptr
  SDK(sdma_nearest_id);
  SDK(sdma_get_process_id);
  SDK(sdma_init_chn);
  SDK(sdma_deinit_chn);
  SDK(sdma_icopy_data);
  SDK(sdma_iquery_chn);
#undef SDK

  DmaResult transfer() noexcept {
    // The qualified SDK copies resident process VAs using its PASID. This
    // synchronous caller keeps the mappings live through receipt completion.
    // Persistent registrations of arbitrary tensor VAs would outlive their
    // mapping generations and make VA reuse unsafe.
    sdma_request_t receipt{};
    std::atomic_thread_fence(std::memory_order_release);
    const int submit = sdma_icopy_data_(channel_, tasks_.data(), tasks_.size(), &receipt);
    // A failed submit can follow partial enqueue. No receipt is not a
    // certificate of nonacceptance.
    if (receipt.req_cnt != tasks_.size()) return DmaResult::unsafe;
    do {
      const int rc = sdma_iquery_chn_(channel_, &receipt);
      if (!rc) {
        std::atomic_thread_fence(std::memory_order_acquire);
        return submit ? DmaResult::unavailable : DmaResult::completed;
      }
      if (rc != SDMA_TASK_UNFINISH && rc != SDMA_RNDCNT_ERR) return DmaResult::unsafe;
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
    } while (Clock::now() < deadline_);
    return DmaResult::unsafe;
  }

  int local_device() {
    cpu_set_t original;
    if (sched_getaffinity(0, sizeof(original), &original)) return -1;
    std::vector<unsigned> cpus;
    if (const auto* configured = std::getenv("VECOPS_THREAD_POOL_CPU_LIST"); configured && *configured) {
      auto parsed = parse_linux_id_list(configured);
      if (!parsed) return -1;
      cpus = std::move(parsed).value();
    } else {
      for (unsigned cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &original)) cpus.push_back(cpu);
    }
    int selected = -1;
    for (auto cpu : cpus) {
      cpu_set_t single;
      CPU_ZERO(&single);
      if (cpu >= CPU_SETSIZE) { selected = -1; break; }
      CPU_SET(cpu, &single);
      if (sched_setaffinity(0, sizeof(single), &single)) { selected = -1; break; }
      const int nearest = sdma_nearest_id_();
      if (nearest < 0 || (selected >= 0 && nearest != selected)) { selected = -1; break; }
      selected = nearest;
    }
    if (sched_setaffinity(0, sizeof(original), &original)) return -1;
    return selected;
  }

public:
  ~SdkCopy() override {
    if (worker_.joinable()) {
      worker_.request_stop();
      { std::lock_guard lock(mutex_); }
      cv_.notify_one();
      worker_.join();
    }
    if (channel_) sdma_deinit_chn_(channel_);
    if (fd_ >= 0) ::close(fd_);
    if (library_) ::dlclose(library_);
  }
  bool open(int rank, int cpu, std::span<const std::string> allowed_devices) {
    library_ = ::dlopen("libsdma_dk.so", RTLD_NOW | RTLD_LOCAL);
    if (!library_) return false;
#define LOAD(name) name##_ = reinterpret_cast<decltype(name##_)>(::dlsym(library_, #name)); if (!name##_) return false
    LOAD(sdma_nearest_id);
    LOAD(sdma_get_process_id);
    LOAD(sdma_init_chn);
    LOAD(sdma_deinit_chn);
    LOAD(sdma_icopy_data);
    LOAD(sdma_iquery_chn);
#undef LOAD
    device_ = local_device();
    if (device_ < 0) return false;
    unsigned channels = 0;
    std::ifstream("/sys/module/sdma_dae/parameters/share_chns") >> channels;
    if (!channels) return false;
    // The SDK resolves the local engine. Rank only spreads queue indices
    // within that engine.
    const auto path = "/dev/sdma" + std::to_string(device_);
    if (!allowed_devices.empty() &&
        std::find(allowed_devices.begin(), allowed_devices.end(), path) == allowed_devices.end()) return false;
    fd_ = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0 || sdma_get_process_id_(fd_, &pasid_)) return false;
    channel_ = sdma_init_chn_(fd_, static_cast<unsigned>(rank) % channels);
    if (!channel_) return false;
    tasks_.reserve(256);
    if (cpu < 0) return true;
    if (cpu >= CPU_SETSIZE) return false;
    worker_ = std::jthread([this, cpu](std::stop_token stop) {
      cpu_set_t affinity;
      CPU_ZERO(&affinity);
      CPU_SET(cpu, &affinity);
      const bool local = sched_setaffinity(0, sizeof(affinity), &affinity) == 0 &&
                         sdma_nearest_id_() == device_;
      std::unique_lock lock(mutex_);
      initialized_ = true;
      ready_ = local;
      cv_.notify_one();
      if (!local) return;
      while (!stop.stop_requested()) {
        cv_.wait(lock, [&] { return pending_ || stop.stop_requested(); });
        if (!pending_) break;
        lock.unlock();
        result_ = transfer();
        lock.lock();
        pending_ = false;
        cv_.notify_one();
      }
    });
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return initialized_; });
    return ready_;
  }
  int device() const noexcept override { return device_; }
  void start(std::span<const DmaSpan> spans, Clock::time_point deadline) override {
    tasks_.resize(spans.size());
    for (std::size_t i = 0; i < spans.size(); ++i) {
      auto& task = tasks_[i];
      task = {};
      task.src_addr = reinterpret_cast<std::uintptr_t>(spans[i].source);
      task.dst_addr = reinterpret_cast<std::uintptr_t>(spans[i].destination);
      task.src_process_id = task.dst_process_id = pasid_;
      task.length = spans[i].bytes;
    }
    deadline_ = deadline;
    if (!worker_.joinable()) {
      result_ = transfer();
      return;
    }
    {
      std::lock_guard lock(mutex_);
      pending_ = true;
    }
    cv_.notify_one();
  }
  DmaResult finish() noexcept override {
    if (worker_.joinable()) {
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return !pending_; });
    }
    return result_;
  }
};
} // namespace
#endif

std::unique_ptr<SdmaCopy> open_local_sdma(int rank, int progress_cpu,
                                          std::span<const std::string> allowed_devices) {
#ifdef VECOPS_RUNTIME_HAVE_SDMA
  auto copy = std::make_unique<SdkCopy>();
  try {
    if (copy->open(rank, progress_cpu, allowed_devices)) return copy;
  } catch (const std::system_error&) {
    // An optional progress thread that cannot be created leaves CPU available.
  }
#else
  (void)rank;
  (void)progress_cpu;
  (void)allowed_devices;
#endif
  return {};
}
} // namespace vecops::memory::model::details
