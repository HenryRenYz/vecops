// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#ifndef VECOPS_RUNTIME_GRAPH_EXECUTABLES_H
#define VECOPS_RUNTIME_GRAPH_EXECUTABLES_H

#include "vecops/execution/VectorLength.h"
#include "vecops/runtime/Executable.h"
#include "vecops/runtime/KernelDefinition.h"
#include <cstring>
#include <map>
#include <span>
#include <thread>
#include <vector>

namespace vecops::runtime {
/** Bounded lookup owned by one preparation thread. Handles must identify a
 * unique registration for the lifetime of the lookup. Mutable execution leases
 * and addresses are never shared, including between identical call sites.
 */
class GraphExecutables {
  struct Entry {
    ArgumentMetadata arguments;
    vecops::runtime::SpecializationValues specialization;
    const VecopsThreadPoolV1* pool;
    decltype(VecopsExecutionContext::requested_threads) threads;
    vecops::execution::ArmVectorLengths vector_lengths;
    std::shared_ptr<Executable> executable;
  };

public:
  std::size_t size() const {
    return owner_ == std::this_thread::get_id() ? size_ : 0;
  }

  std::shared_ptr<Executable> lookup(std::uint64_t handle, const ArgumentMetadata& arguments,
      const vecops::runtime::SpecializationValues& specialization, const VecopsExecutionContext& context,
      vecops::execution::ArmVectorLengths lengths) const {
    if (owner_ != std::this_thread::get_id())
      return {};
    const auto found = entries_.find(handle);
    if (found == entries_.end())
      return {};
    for (const auto& entry : found->second) {
      if (entry.threads == context.requested_threads && entry.pool == context.thread_pool &&
          entry.vector_lengths == lengths && entry.specialization == specialization &&
          equal_arguments(entry.arguments.values(), arguments.values()))
        return entry.executable;
    }
    return {};
  }

  void remember(std::uint64_t handle, const ArgumentMetadata& arguments,
      const vecops::runtime::SpecializationValues& specialization, const VecopsExecutionContext& context,
      vecops::execution::ArmVectorLengths lengths, const std::shared_ptr<Executable>& executable) {
    if (owner_ != std::this_thread::get_id() || size_ == 1024)
      return;
    for (const auto& value : arguments.values()) {
      if (const auto* tensor = std::get_if<TensorView>(&value); tensor && tensor->data != nullptr)
        return;
    }
    entries_[handle].push_back({arguments, specialization, context.thread_pool, context.requested_threads,
                                lengths, executable});
    ++size_;
  }

private:
  static bool equal_arguments(std::span<const Value> a, std::span<const Value> b) {
    if (a.size() != b.size())
      return false;
    for (std::size_t index = 0; index < a.size(); ++index) {
      if (a[index].index() != b[index].index())
        return false;
      if (const auto* tensor = std::get_if<TensorView>(&a[index])) {
        const auto& other = std::get<TensorView>(b[index]);
        if (other.data != nullptr || tensor->byte_offset != other.byte_offset || tensor->dtype != other.dtype ||
            tensor->device_type != other.device_type || tensor->device_index != other.device_index ||
            tensor->flags != other.flags || tensor->sizes != other.sizes || tensor->strides != other.strides)
          return false;
      } else if (const auto* scalar = std::get_if<Scalar>(&a[index])) {
        const auto& other = std::get<Scalar>(b[index]);
        if (scalar->dtype != other.dtype || std::memcmp(&scalar->value, &other.value, sizeof(scalar->value)) != 0)
          return false;
      }
    }
    return true;
  }

  const std::thread::id owner_ = std::this_thread::get_id();
  std::map<std::uint64_t, std::vector<Entry>> entries_;
  std::size_t size_ = 0;
};

} // namespace vecops::runtime
#endif
