// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#include "vecops/memory/Model.h"

#include <c10/core/CPUAllocator.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <mutex>
#include <unordered_map>
#include <unistd.h>

namespace {
namespace mm = vecops::memory::model;

template <class T>
T unwrap(mm::Result<T> result) {
  if (!result) {
    const auto& error = std::get<mm::Error>(result.state);
    if (error.code == "out_of_memory" || error.code == "capacity_exhausted" ||
        error.code == "shared_capacity.exhausted" || error.code == "shared_capacity.physical_free")
      TORCH_CHECK_WITH(OutOfMemoryError, false, "VecOps CPU allocation: ", error.code, ": ", error.message);
    TORCH_CHECK(false, "VecOps CPU allocator: ", error.code, ": ", error.message);
  }
  return std::move(result).value();
}

class TorchAllocator final : public c10::Allocator {
public:
  TorchAllocator(std::shared_ptr<mm::MemoryArena> arena, mm::AllocateRequest request)
    : arena_(std::move(arena)), request_(std::move(request)) {
  }

  c10::DataPtr allocate(std::size_t bytes) override {
    if (!bytes)
      return {nullptr, c10::DeviceType::CPU};
    TORCH_CHECK(creator_ == ::getpid(), "install the VecOps CPU allocator in the inference worker after forking");
    auto request = request_;
    request.bytes = bytes;
    // Small private tensors share mapped pages with other eager allocations.
    // Above a page use ordinary range allocation, with topology-aware splitting.
    if (bytes < arena_->page_bytes()) {
      request.allow_split = false;
      request.suballocation_alignment_bytes = 64;
    }
    auto allocation = unwrap(arena_->allocate(request));
    void* address = unwrap(allocation.data());
    auto& shard = registry(address);
    {
      const std::lock_guard lock(shard.mutex);
      const bool inserted = shard.allocations.try_emplace(address, std::move(allocation)).second;
      TORCH_INTERNAL_ASSERT(inserted, "VecOps CPU allocator returned a live address");
    }
    c10::DataPtr ownership(address, address, retire, c10::DeviceType::CPU);
    c10::profiledCPUMemoryReporter().New(address, bytes);
    return ownership;
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return retire;
  }
  void copy_data(void* dest, const void* src, std::size_t bytes) const override {
    default_copy_data(dest, src, bytes);
  }
  bool configured_for(const mm::MemoryArena* arena, const mm::AllocateRequest& request) const {
    return creator_ == ::getpid() && arena_.get() == arena &&
           request_.preferred_pool == request.preferred_pool &&
           request_.allowed_pools == request.allowed_pools;
  }

  static void install(std::shared_ptr<mm::MemoryArena> arena, const std::string& preferred,
                      const std::vector<std::string>& allowed) {
    const std::lock_guard lock(installation_mutex_);
    mm::AllocateRequest request{0, preferred, true, true, allowed};
    if (instance_) {
      TORCH_CHECK(instance_->configured_for(arena.get(), request),
                  "the process already has a different VecOps CPU allocation policy");
      return;
    }
    unwrap(arena->allocation_pools(request));
    TORCH_CHECK(arena->page_bytes() >= 64, "VecOps CPU allocator requires 64-byte alignment");
    auto owner = std::make_unique<TorchAllocator>(std::move(arena), std::move(request));
    instance_ = owner.get();
    c10::SetCPUAllocator(instance_, 255);
    TORCH_CHECK(c10::GetCPUAllocator() == owner.release(), "Torch did not install the VecOps CPU allocator");
  }

private:
  struct Shard {
    std::mutex mutex;
    std::unordered_map<void*, mm::Allocation> allocations;
  };
  Shard& registry(void* address) {
    return shards_[(reinterpret_cast<std::uintptr_t>(address) >> 6) % shards_.size()];
  }
  static void retire(void* address) {
    if (!address || instance_->creator_ != ::getpid())
      return;
    auto& shard = instance_->registry(address);
    decltype(Shard::allocations)::node_type released;
    {
      const std::lock_guard lock(shard.mutex);
      released = shard.allocations.extract(address);
    }
    if (!released)
      std::terminate();
    c10::profiledCPUMemoryReporter().Delete(address);
    // Drop the range outside the registry lock. Arena retirement has its own lock.
  }

  static inline std::mutex installation_mutex_;
  static inline TorchAllocator* instance_ = nullptr;
  const pid_t creator_ = ::getpid();
  std::shared_ptr<mm::MemoryArena> arena_;
  const mm::AllocateRequest request_;
  std::array<Shard, 64> shards_;
};
} // namespace

PYBIND11_MODULE(libvecops_torch_rt, module) {
  module.def("install", &TorchAllocator::install, pybind11::arg("arena"),
             pybind11::arg("preferred"), pybind11::arg("allowed"));
}
