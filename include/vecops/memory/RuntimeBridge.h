// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "vecops/memory/Model.h"
#include <atomic>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace vecops::memory::bridge {
/** Process-local interop for extensions with independent Python type registries.
 *
 * The named capsule contains this descriptor, never an integer runtime address.
 * Only the exporting DSO touches its shared_ptr/control block. Each importer
 * retains the opaque owner and releases it through the exporter callback after
 * its final native user. Copying a Python capsule is not required for retention.
 *
 * This is a C-compatible function-table boundary to an explicitly versioned C++
 * interface, not a stable C API to memory operations. Increment interface_revision
 * when an exported object's vtable or its argument/result data ABI changes. Exporter and
 * importer must also use the same standard-library ABI. Descriptors and callbacks
 * must originate from a trusted loaded extension and remain process-local.
 */
inline constexpr char capsule_name[] = "vecops.memory.MemoryRuntimeBridge.v1";
inline constexpr char backing_capsule_name[] = "vecops.memory.SharedBackingBridge.v1";
inline constexpr std::uint32_t interface_revision = 6;
inline constexpr std::uint64_t type_tag = 0x5645434f50534d52ULL;
inline constexpr std::uint64_t backing_type_tag = 0x5645434f50424143ULL;
#if defined(_LIBCPP_VERSION)
#  define VECOPS_MEMORY_BRIDGE_STRINGIFY_INNER(x) #x
#  define VECOPS_MEMORY_BRIDGE_STRINGIFY(x) VECOPS_MEMORY_BRIDGE_STRINGIFY_INNER(x)
inline constexpr char cxx_abi[] = "libc++:" VECOPS_MEMORY_BRIDGE_STRINGIFY(_LIBCPP_ABI_VERSION);
#  undef VECOPS_MEMORY_BRIDGE_STRINGIFY
#  undef VECOPS_MEMORY_BRIDGE_STRINGIFY_INNER
#elif defined(__GLIBCXX__) && _GLIBCXX_USE_CXX11_ABI
inline constexpr char cxx_abi[] = "libstdc++:cxx11=1";
#elif defined(__GLIBCXX__)
inline constexpr char cxx_abi[] = "libstdc++:cxx11=0";
#else
#  error "MemoryRuntime bridge requires a known C++ standard-library ABI"
#endif

struct Descriptor {
  std::uint32_t struct_size;
  std::uint32_t bridge_version;
  std::uint32_t runtime_interface_revision;
  std::uint32_t pointer_bytes;
  std::uint64_t runtime_type;
  const char* standard_library_abi;
  void* context;
  void* (*get_object)(void*) noexcept;
  void (*retain)(void*) noexcept;
  void (*release)(void*) noexcept;
};
static_assert(std::is_standard_layout_v<Descriptor>);

inline void validate(const Descriptor& value, std::uint64_t expected_type = type_tag) {
  if (value.struct_size != sizeof(Descriptor) || value.bridge_version != 1 ||
      value.runtime_interface_revision != interface_revision || value.runtime_type != expected_type)
    throw std::invalid_argument(expected_type == type_tag ? "incompatible MemoryRuntime bridge type/version"
                                                          : "incompatible SharedBacking bridge type/version");
  if (value.pointer_bytes != sizeof(void*) || !value.standard_library_abi ||
      std::strcmp(value.standard_library_abi, cxx_abi))
    throw std::invalid_argument("incompatible MemoryRuntime C++ standard-library ABI");
  if (!value.context || !value.get_object || !value.retain || !value.release)
    throw std::invalid_argument("incomplete memory bridge owner callbacks");
}

namespace details {
template <typename Object>
std::shared_ptr<Object> acquire(const Descriptor& value, std::uint64_t expected_type) {
  validate(value, expected_type);
  value.retain(value.context);
  auto* object = static_cast<Object*>(value.get_object(value.context));
  if (!object) {
    value.release(value.context);
    throw std::invalid_argument("empty memory bridge owner");
  }
  // shared_ptr invokes this deleter if allocating its local control block fails.
  return {object, [context = value.context, release = value.release](Object*) {
            release(context);
          }};
}

template <typename Object>
struct Owner {
  std::atomic<std::uint64_t> references{1};
  std::shared_ptr<Object> object;
  Descriptor descriptor;
  Owner(std::shared_ptr<Object> value, std::uint64_t object_type)
    : object(std::move(value)),
      descriptor{sizeof(Descriptor), 1, interface_revision, sizeof(void*), object_type, cxx_abi, this,
                 [](void* p) noexcept -> void* { return static_cast<Owner*>(p)->object.get(); },
                 [](void* p) noexcept { static_cast<Owner*>(p)->references.fetch_add(1, std::memory_order_relaxed); },
                 [](void* p) noexcept {
                   auto* owner = static_cast<Owner*>(p);
                   if (owner->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
                     delete owner;
                 }} {
  }
};
} // namespace details
inline std::shared_ptr<model::MemoryRuntime> acquire(const Descriptor& value) {
  return details::acquire<model::MemoryRuntime>(value, type_tag);
}
inline std::shared_ptr<model::SharedBacking> acquire_backing(const Descriptor& value) {
  return details::acquire<model::SharedBacking>(value, backing_type_tag);
}
struct ReleaseDescriptor {
  void operator()(Descriptor* value) const noexcept {
    if (value)
      value->release(value->context);
  }
};
using Export = std::unique_ptr<Descriptor, ReleaseDescriptor>;
inline Export export_runtime(std::shared_ptr<model::MemoryRuntime> runtime) {
  if (!runtime)
    throw std::invalid_argument("cannot export an empty MemoryRuntime");
  auto* owner = new details::Owner(std::move(runtime), type_tag);
  return Export(&owner->descriptor);
}
inline Export export_backing(std::shared_ptr<model::SharedBacking> backing) {
  if (!backing)
    throw std::invalid_argument("cannot export an empty SharedBacking");
  auto* owner = new details::Owner(std::move(backing), backing_type_tag);
  return Export(&owner->descriptor);
}
} // namespace vecops::memory::bridge
