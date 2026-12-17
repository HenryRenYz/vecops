// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
// Dispatcher registration and synchronous Torch-to-VecOps ABI translation.
#include <ATen/core/Tensor.h>
#include <ATen/Parallel.h>
#include <c10/util/ParallelGuard.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/library.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>
#include "vecops/runtime/OperatorBridgeAbi.h"
namespace {
using Invoke = decltype(&vecops_operator_bridge_invoke_v1);
using GompParallel = void (*)(void (*)(void*), void*, unsigned int, unsigned int);
using OmpInt = int (*)();
// This registration ABI is private to the on-demand adapter and its Python
// loader. Torch types stay entirely within this translation unit.
struct Argument {
  uint32_t dtype;
  uint32_t flags;
  bool operator==(const Argument&) const = default;
};
struct BorrowedSpecialization { const char* name; uint32_t kind; };
struct Specialization {
  std::string name;
  uint32_t kind;
  bool operator==(const Specialization&) const = default;
};

struct Registration {
  uint32_t struct_size;
  const char* library;
  const char* name;
  const char* schema;
  uint64_t handle;
  Invoke invoke;
  const Argument* arguments;
  uint32_t argument_count;
  const BorrowedSpecialization* specs;
  uint32_t spec_count;
  const VecopsThreadPoolV1* pool;
  GompParallel gomp;
  OmpInt get_max, get_num, get_id, is_nested;
};
std::atomic<const VecopsAllocationObserverV1*> allocation_observer{nullptr};

struct State;
struct Work {
  State* state;
  uint32_t count;
  void* context;
  VecopsParallelTaskFn body;
  std::atomic_flag failed = ATOMIC_FLAG_INIT;
  std::exception_ptr exception;
};
struct State {
  uint64_t handle;
  Invoke invoke;
  std::string schema;
  std::vector<Argument> arguments;
  std::vector<Specialization> specs;
  const VecopsThreadPoolV1* pool;
  GompParallel gomp;
  OmpInt get_max, get_num, get_id, is_nested;
  VecopsThreadPoolV1 torch_pool;
  explicit State(const Registration& registration);

  const VecopsThreadPoolV1* execution_pool() const { return pool ? pool : &torch_pool; }
};
uint32_t max_threads(void* p) {
  auto* s = static_cast<State*>(p);
  return static_cast<uint32_t>(std::max(1, s->gomp ? s->get_max() : at::get_num_threads()));
}
uint32_t in_parallel(void* p) {
  auto* s = static_cast<State*>(p);
  return s->gomp ? (s->is_nested() != 0) : at::in_parallel_region();
}
void work_gomp(void* p) noexcept {
  auto& w = *static_cast<Work*>(p);
  auto* s = w.state;
  const int nt = s->get_num(), tid = s->get_id();
  const int64_t active = std::min<int64_t>(nt, w.count);
  if (tid >= active)
    return;
  const int64_t chunk = (w.count + active - 1) / active;
  const int64_t begin = tid * chunk, end = std::min<int64_t>(w.count, begin + chunk);
  try {
    at::internal::ThreadIdGuard id_guard(tid);
    c10::ParallelGuard parallel_guard(true);
    for (int64_t i = begin; i < end; ++i)
      w.body(w.context, static_cast<uint32_t>(i), w.count);
  } catch (...) {
    if (!w.failed.test_and_set(std::memory_order_relaxed))
      w.exception = std::current_exception();
  }
}
int32_t parallel_for(void* p, uint32_t count, void* context, VecopsParallelTaskFn body, VecopsError* error) {
  auto* s = static_cast<State*>(p);
  if (!body || !count)
    return VECOPS_STATUS_OK;
  try {
    if (s->gomp)
      at::internal::lazy_init_num_threads();
    if (count <= 1 || in_parallel(p) || max_threads(p) <= 1) {
      at::internal::ThreadIdGuard id_guard(0);
      c10::ParallelGuard parallel_guard(true);
      for (uint32_t i = 0; i < count; ++i)
        body(context, i, count);
    } else if (s->gomp) {
      Work w{s, count, context, body};
      s->gomp(&work_gomp, &w, 0, 0);
      if (w.exception)
        std::rethrow_exception(w.exception);
    } else {
      at::parallel_for(0, count, 1, [=](int64_t b, int64_t e) {
        for (auto i = b; i < e; ++i)
          body(context, static_cast<uint32_t>(i), count);
      });
    }
    return VECOPS_STATUS_OK;
  } catch (const std::exception& e) {
    if (error && error->struct_size >= sizeof(VecopsError)) {
      error->code = VECOPS_STATUS_EXECUTION_ERROR;
      size_t n = std::strlen(e.what());
      error->message_required = n + 1;
      if (error->message && error->message_capacity) {
        n = std::min(n, error->message_capacity - 1);
        std::memcpy(error->message, e.what(), n);
        error->message[n] = 0;
      }
    }
    return VECOPS_STATUS_EXECUTION_ERROR;
  } catch (...) {
    return VECOPS_STATUS_EXECUTION_ERROR;
  }
}
State::State(const Registration& registration)
  : handle(registration.handle)
  , invoke(registration.invoke)
  , schema(registration.schema)
  , pool(registration.pool)
  , gomp(registration.gomp)
  , get_max(registration.get_max)
  , get_num(registration.get_num)
  , get_id(registration.get_id)
  , is_nested(registration.is_nested)
  , torch_pool{sizeof(VecopsThreadPoolV1),
               VECOPS_THREAD_POOL_ABI_MAJOR,
               VECOPS_THREAD_POOL_ABI_MINOR,
               UINT64_C(0x746f726368),
               this,
               &max_threads,
               &in_parallel,
               &parallel_for,
               nullptr,
               nullptr,
               0} {
  for (uint32_t i = 0; i < registration.argument_count; ++i)
    arguments.push_back(registration.arguments[i]);
  for (uint32_t i = 0; i < registration.spec_count; ++i) {
    const auto& spec = registration.specs[i];
    TORCH_CHECK(spec.name, "missing specialization name");
    specs.push_back({spec.name, spec.kind});
  }
}
uint32_t dtype_to_abi(c10::ScalarType d) {
  switch (d) {
  case c10::ScalarType::Bool:
    return VECOPS_DTYPE_BOOL;
  case c10::ScalarType::Char:
    return VECOPS_DTYPE_I8;
  case c10::ScalarType::Byte:
    return VECOPS_DTYPE_U8;
  case c10::ScalarType::Short:
    return VECOPS_DTYPE_I16;
  case c10::ScalarType::UInt16:
    return VECOPS_DTYPE_U16;
  case c10::ScalarType::Int:
    return VECOPS_DTYPE_I32;
  case c10::ScalarType::UInt32:
    return VECOPS_DTYPE_U32;
  case c10::ScalarType::Long:
    return VECOPS_DTYPE_I64;
  case c10::ScalarType::UInt64:
    return VECOPS_DTYPE_U64;
  case c10::ScalarType::Half:
    return VECOPS_DTYPE_F16;
  case c10::ScalarType::BFloat16:
    return VECOPS_DTYPE_BF16;
  case c10::ScalarType::Float:
    return VECOPS_DTYPE_F32;
  case c10::ScalarType::Double:
    return VECOPS_DTYPE_F64;
  default:
    TORCH_CHECK(false, "unsupported Torch dtype ", d);
  }
}
VecopsValue tensor_value(const at::Tensor* t, uint64_t flags) {
  VecopsValue v{};
  v.struct_size = sizeof(v);
  if (!t) {
    v.kind = VECOPS_VALUE_NONE;
    return v;
  }
  TORCH_CHECK(t->defined() && t->device().is_cpu() && t->layout() == c10::Layout::Strided,
              "vecops bridge requires defined strided CPU tensors");
  v.kind = VECOPS_VALUE_TENSOR;
  v.value.tensor = VecopsTensorView{sizeof(VecopsTensorView),
                                    (flags & VECOPS_TENSOR_WRITE) ? const_cast<at::Tensor*>(t)->mutable_data_ptr()
                                                                  : const_cast<void*>(t->const_data_ptr()),
                                    0,
                                    VECOPS_DEVICE_CPU,
                                    t->device().index(),
                                    dtype_to_abi(t->scalar_type()),
                                    static_cast<uint32_t>(t->dim()),
                                    t->sizes().data(),
                                    t->strides().data(),
                                    flags};
  return v;
}
VecopsValue scalar_value(int64_t x, uint32_t d) {
  VecopsValue v{};
  v.struct_size = sizeof(v);
  v.kind = VECOPS_VALUE_SCALAR;
  v.value.scalar.struct_size = sizeof(VecopsScalar);
  v.value.scalar.dtype = d;
  v.value.scalar.value.i64 = x;
  return v;
}
VecopsValue uscalar_value(uint64_t x, uint32_t d) {
  VecopsValue v{};
  v.struct_size = sizeof(v);
  v.kind = VECOPS_VALUE_SCALAR;
  v.value.scalar.struct_size = sizeof(VecopsScalar);
  v.value.scalar.dtype = d;
  v.value.scalar.value.u64 = x;
  return v;
}
VecopsValue fscalar_value(double x, uint32_t d) {
  VecopsValue v{};
  v.struct_size = sizeof(v);
  v.kind = VECOPS_VALUE_SCALAR;
  v.value.scalar.struct_size = sizeof(VecopsScalar);
  v.value.scalar.dtype = d;
  v.value.scalar.value.f64 = x;
  return v;
}
VecopsSpecializationArgument int_spec(const char* n, int64_t x) {
  VecopsSpecializationArgument v{};
  v.struct_size = sizeof(v);
  v.kind = VECOPS_SPECIALIZATION_CONST_INT;
  v.name = n;
  v.value.integer = x;
  return v;
}
VecopsSpecializationArgument dtype_spec(const char* n, uint32_t x) {
  VecopsSpecializationArgument v{};
  v.struct_size = sizeof(v);
  v.kind = VECOPS_SPECIALIZATION_DTYPE;
  v.name = n;
  v.value.dtype = x;
  return v;
}
VecopsValue boxed_value(const Argument& argument, const c10::IValue& value) {
  if (argument.flags)
    return tensor_value(value.isNone() ? nullptr : &value.toTensor(), argument.flags);
  switch (argument.dtype) {
  case VECOPS_DTYPE_BOOL:
    return uscalar_value(value.toBool(), argument.dtype);
  case VECOPS_DTYPE_U8:
  case VECOPS_DTYPE_U16:
  case VECOPS_DTYPE_U32:
  case VECOPS_DTYPE_U64:
    return uscalar_value(static_cast<uint64_t>(value.toInt()), argument.dtype);
  case VECOPS_DTYPE_F16:
  case VECOPS_DTYPE_BF16:
  case VECOPS_DTYPE_F32:
  case VECOPS_DTYPE_F64:
    return fscalar_value(value.toDouble(), argument.dtype);
  default:
    return scalar_value(value.toInt(), argument.dtype);
  }
}

void invoke_operator(const State& state, c10::ArrayRef<VecopsValue> values,
                     c10::ArrayRef<VecopsSpecializationArgument> specs) {
  const auto* pool = state.execution_pool();
  VecopsExecutionContext context{};
  context.struct_size = sizeof(context);
  context.thread_pool = pool;
  context.requested_threads = pool->max_parallelism(pool->context);
  context.allocation_observer = allocation_observer.load(std::memory_order_acquire);
  VecopsCall call{sizeof(call), static_cast<uint32_t>(values.size()), values.data(), nullptr, 0, &context};
  std::array<char, 1024> message{};
  VecopsError error{sizeof(error), 0, message.data(), message.size(), 0};
  const auto result = state.invoke(state.handle, &call, static_cast<uint32_t>(specs.size()), specs.data(), &error);
  TORCH_CHECK(result == VECOPS_STATUS_OK, message.data());
}

struct Boxed : c10::OperatorKernel {
  std::shared_ptr<const State> state;
  explicit Boxed(std::shared_ptr<const State> s) : state(std::move(s)) {}

  void operator()(const c10::OperatorHandle&, c10::DispatchKeySet, c10::Stack* stack) {
    const auto argument_count = state->arguments.size();
    const auto spec_count = state->specs.size();
    TORCH_CHECK(stack->size() >= argument_count + spec_count, "Torch bridge stack underflow");
    const auto base = stack->size() - argument_count - spec_count;
    c10::SmallVector<VecopsValue, 12> values;
    for (size_t i = 0; i < argument_count; ++i)
      values.push_back(boxed_value(state->arguments[i], (*stack)[base + i]));
    c10::SmallVector<VecopsSpecializationArgument, 8> specs;
    for (size_t i = 0; i < spec_count; ++i) {
      const auto& value = (*stack)[base + argument_count + i];
      const auto& spec = state->specs[i];
      if (!value.isNone())
        specs.push_back(spec.kind == VECOPS_SPECIALIZATION_CONST_INT
            ? int_spec(spec.name.c_str(), value.toInt())
            : dtype_spec(spec.name.c_str(), dtype_to_abi(value.toScalarType())));
    }
    invoke_operator(*state, values, specs);
    stack->resize(base);
  }
};

struct Entry {
  std::shared_ptr<State> state;
  // The Python bridge already owns the schema and metadata implementation.
  std::unique_ptr<torch::Library> cpu;
};

std::mutex registry_mutex;
std::unordered_map<std::string, Entry> registrations;

void check_repeat(const State& old, const State& current) {
  TORCH_CHECK(old.handle == current.handle && old.invoke == current.invoke && old.schema == current.schema &&
              old.arguments == current.arguments && old.specs == current.specs &&
              old.pool == current.pool && old.gomp == current.gomp && old.get_max == current.get_max &&
              old.get_num == current.get_num && old.get_id == current.get_id && old.is_nested == current.is_nested,
              "registration key already owns a different operator handle or bridge context");
}
} // namespace

extern "C" VECOPS_RUNTIME_EXPORT int32_t vecops_torch_bridge_register_v5(
    const Registration* registration, const VecopsThreadPoolV1** pool_out, char* message, size_t capacity) {
  try {
    TORCH_CHECK(registration && registration->struct_size == sizeof(Registration) && pool_out,
        "unsupported Torch bridge registration ABI");
    const auto& r = *registration;
    TORCH_CHECK(r.library && r.name && r.schema && r.invoke && (!r.argument_count || r.arguments) &&
                (!r.spec_count || r.specs), "invalid Torch bridge registration");
    TORCH_CHECK(!(r.gomp || r.get_max || r.get_num || r.get_id || r.is_nested) ||
                (r.gomp && r.get_max && r.get_num && r.get_id && r.is_nested), "incomplete GOMP function table");
    auto state = std::make_shared<State>(r);
    const auto key = std::string(r.library) + "::" + r.name;
    std::lock_guard lock(registry_mutex);
    if (const auto found = registrations.find(key); found != registrations.end()) {
      check_repeat(*found->second.state, *state);
      *pool_out = found->second.state->execution_pool();
      return VECOPS_STATUS_OK;
    }

    c10::Dispatcher::singleton().findSchemaOrThrow(key.c_str(), "");
    auto cpu = std::make_unique<torch::Library>(
        torch::Library::Kind::IMPL, r.library, c10::DispatchKey::CPU, __FILE__, __LINE__);
    cpu->impl(r.name, torch::CppFunction::makeFromBoxedFunctor(std::make_unique<Boxed>(state)));
    registrations.emplace(key, Entry{state, std::move(cpu)});
    *pool_out = state->execution_pool();
    return VECOPS_STATUS_OK;
  } catch (const std::exception& error) {
    if (message && capacity) {
      const auto size = std::min(std::strlen(error.what()), capacity - 1);
      std::memcpy(message, error.what(), size);
      message[size] = 0;
    }
    return VECOPS_STATUS_EXECUTION_ERROR;
  } catch (...) {
    return VECOPS_STATUS_EXECUTION_ERROR;
  }
}

extern "C" VECOPS_RUNTIME_EXPORT void vecops_torch_bridge_set_allocation_observer_v1(
    const VecopsAllocationObserverV1* observer) {
  allocation_observer.store(observer, std::memory_order_release);
}

extern "C" VECOPS_RUNTIME_EXPORT void vecops_torch_bridge_unregister_v5(
    const char* library, const char* name, uint64_t handle) {
  const auto key = std::string(library) + "::" + name;
  std::lock_guard lock(registry_mutex);
  const auto found = registrations.find(key);
  if (found != registrations.end() && found->second.state->handle == handle)
    registrations.erase(found);
}


namespace {
namespace py = pybind11;

struct TensorMetadata {
  explicit TensorMetadata(const at::Tensor& tensor)
      : dtype(tensor.scalar_type()), device(tensor.device()), gradient(tensor.requires_grad()),
        inference(tensor.is_inference()), shape(tensor.sizes().vec()), strides(tensor.strides().vec()) {}

  bool matches(const at::Tensor& tensor) const {
    return tensor.layout() == at::kStrided && !tensor.is_nested() && tensor.device() == device &&
           tensor.scalar_type() == dtype && tensor.requires_grad() == gradient &&
           tensor.is_inference() == inference && tensor.sizes().equals(shape) &&
           tensor.strides().equals(strides);
  }

  at::ScalarType dtype;
  at::Device device;
  bool gradient;
  bool inference;
  std::vector<std::int64_t> shape;
  std::vector<std::int64_t> strides;
};

bool exact_type(py::handle value, const py::type& expected) {
  return Py_TYPE(value.ptr()) == reinterpret_cast<PyTypeObject*>(expected.ptr());
}

py::object tensor_metadata_guard(py::type type, const py::tuple& arguments) {
  if (arguments.empty()) return py::none();
  std::vector<TensorMetadata> metadata;
  metadata.reserve(arguments.size());
  for (auto argument : arguments) {
    if (!exact_type(argument, type)) return py::none();
    const auto tensor = argument.cast<at::Tensor>();
    if (!tensor.device().is_cpu() || tensor.layout() != at::kStrided || tensor.is_nested())
      return py::none();
    metadata.emplace_back(tensor);
  }
  return py::cpp_function(
      [type = std::move(type), metadata = std::move(metadata)](const py::tuple& values) {
        if (values.size() != metadata.size()) return false;
        for (std::size_t i = 0; i != metadata.size(); ++i) {
          const auto value = values[i];
          if (!exact_type(value, type) || !metadata[i].matches(value.cast<at::Tensor>()))
            return false;
        }
        return true;
      });
}
} // namespace

// The loaded dispatcher library also exports this optional-to-load Python
// entry point. It remains independent of the SDK's native allocator module.
PYBIND11_MODULE(_tensor_metadata_adapter, module) {
  module.def("tensor_metadata_guard", tensor_metadata_guard);
}
