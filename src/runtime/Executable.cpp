// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file Executable.cpp
 * @brief Validation, dynamic loading, workspace queries, and kernel execution.
 *
 * Artifact metadata is validated before it is exposed to callers. Public
 * invocation performs specialization checks again before crossing the C ABI.
 */

#include "DimensionArithmetic.h"
#include "vecops/runtime/Executable.h"
#include "vecops/platform/Geometry.h"
#include "vecops/execution/WorkspaceArena.h"
#include <atomic>
#include <algorithm>

#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <sstream>

#if defined(__unix__) || defined(__APPLE__)
#  include <dlfcn.h>
#endif

namespace vecops::runtime {
namespace {

// The cache keeps the artifact loaded until its scratch destructor has run.
// One slot holds at most one placement; resource scope changes retire all slots.
struct EagerWorkspaceSlot {
  std::shared_ptr<LoadedModule> module;
  std::shared_ptr<execution::WorkspaceArenaProvider> local_provider;
  std::shared_ptr<const VecopsWorkspaceArenaProvider> local_provider_abi;
  uint64_t provider_identity;
  const VecopsThreadPoolV1* pool;
  uint64_t last_use;
  VecopsWorkspaceReplaySlotV1 abi{sizeof(abi), nullptr, nullptr};

  ~EagerWorkspaceSlot() {
    if (abi.destroy) abi.destroy(abi.state);
  }
};
thread_local std::array<std::shared_ptr<EagerWorkspaceSlot>, 4> eager_workspace_slots;
thread_local uint64_t eager_workspace_clock = 0;

class EagerWorkspaceCall {
public:
  EagerWorkspaceCall(const std::shared_ptr<LoadedModule>& module, const VecopsCall& call)
    : call_(call) {
    const auto* context = call.context;
    if (call.workspace || call.workspace_size || !context ||
        context->struct_size < offsetof(VecopsExecutionContext, enable_workspace_replay) +
                                 sizeof(context->enable_workspace_replay) ||
        !context->enable_workspace_replay || context->workspace_replay)
      return;
    std::memcpy(&context_, context, std::min<std::size_t>(context->struct_size, sizeof(context_)));
    const auto* provider = context_.workspace_provider;
    if (provider && provider->struct_size < offsetof(VecopsWorkspaceArenaProvider, context)) return;
    auto local_provider = provider ? nullptr : execution::default_workspace_arena_provider();
    const auto identity = provider ? provider->identity : 0;
    auto* replacement = &eager_workspace_slots.front();
    for (auto& slot : eager_workspace_slots) {
      if (slot && slot->module == module && slot->provider_identity == identity &&
          slot->local_provider == local_provider && slot->pool == context_.thread_pool) {
        owner_ = slot;
        break;
      }
      if (!slot || (*replacement && slot->last_use < (*replacement)->last_use)) replacement = &slot;
    }
    if (!owner_) {
      owner_ = std::make_shared<EagerWorkspaceSlot>();
      owner_->module = module;
      if (local_provider) {
        owner_->local_provider_abi = execution::workspace_arena_provider_to_abi(local_provider);
        owner_->local_provider = std::move(local_provider);
      }
      owner_->provider_identity = identity;
      owner_->pool = context_.thread_pool;
      *replacement = owner_;
    }
    owner_->last_use = ++eager_workspace_clock;
    context_.struct_size = sizeof(context_);
    if (owner_->local_provider_abi) context_.workspace_provider = owner_->local_provider_abi.get();
    context_.workspace_replay = &owner_->abi;
    call_.context = &context_;
  }

  const VecopsCall& abi() const { return call_; }

private:
  VecopsCall call_;
  VecopsExecutionContext context_{};
  std::shared_ptr<EagerWorkspaceSlot> owner_;
};

constexpr std::size_t kErrorCapacity = 1024;

template <typename T>
const T& strided_element(const T* data, std::uint32_t stride, std::size_t index) {
  // ABI descriptor arrays may use a larger, append-only record stride.  Avoid
  // pointer arithmetic in T units so a v1 runtime reads only each v1 prefix.
  const auto* bytes = reinterpret_cast<const std::byte*>(data);
  return *reinterpret_cast<const T*>(bytes + stride * index);
}

Status make_status(StatusCode code, std::string message) {
  return Status(code, std::move(message));
}

Status validate_descriptor(const VecopsKernelDescriptorV1* descriptor) {
  if (descriptor == nullptr) {
    return make_status(StatusCode::AbiMismatch, "kernel query returned a null descriptor");
  }
  if (descriptor->struct_size < sizeof(VecopsKernelDescriptorV1)) {
    return make_status(StatusCode::AbiMismatch, "kernel descriptor is smaller than the current ABI");
  }
  if (descriptor->abi_version_major != VECOPS_KERNEL_ABI_VERSION_MAJOR ||
      descriptor->abi_version_minor > VECOPS_KERNEL_ABI_VERSION_MINOR) {
    return make_status(StatusCode::AbiMismatch, "kernel ABI version is not supported by this runtime");
  }
  if (descriptor->operator_name == nullptr || descriptor->specialization_key == nullptr) {
    return make_status(StatusCode::AbiMismatch, "kernel descriptor has no operator or specialization name");
  }
  if (descriptor->num_parameters != 0 && descriptor->parameters == nullptr) {
    return make_status(StatusCode::AbiMismatch, "kernel descriptor has no parameter array");
  }
  if (descriptor->num_parameters != 0 && (descriptor->parameter_stride < sizeof(VecopsParameterDescriptor) ||
                                          descriptor->parameter_stride % alignof(VecopsParameterDescriptor) != 0)) {
    return make_status(StatusCode::AbiMismatch, "kernel has an invalid parameter stride");
  }
  if (descriptor->run == nullptr) {
    return make_status(StatusCode::AbiMismatch, "kernel descriptor has no run entry point");
  }
  for (std::uint32_t index = 0; index < descriptor->num_parameters; ++index) {
    const auto& parameter = strided_element(descriptor->parameters, descriptor->parameter_stride, index);
    if (parameter.struct_size < sizeof(VecopsParameterDescriptor) || parameter.name == nullptr) {
      return make_status(StatusCode::AbiMismatch, "kernel has an invalid parameter descriptor");
    }
    if (parameter.kind == VECOPS_VALUE_TENSOR) {
      const auto& tensor = parameter.constraint.tensor;
      if (tensor.struct_size < sizeof(VecopsTensorParameter) || tensor.rank < -1 ||
          (tensor.rank > 0 && tensor.sizes == nullptr) ||
          (tensor.rank > 0 && (tensor.dimension_constraint_stride < sizeof(VecopsDimensionConstraint) ||
                               tensor.dimension_constraint_stride % alignof(VecopsDimensionConstraint) != 0)) ||
          (tensor.rank == -1 && (tensor.sizes != nullptr || tensor.strides != nullptr))) {
        return make_status(StatusCode::AbiMismatch, "kernel has an invalid tensor constraint");
      }
      for (std::int32_t axis = 0; axis < tensor.rank; ++axis) {
        const auto& size = strided_element(tensor.sizes, tensor.dimension_constraint_stride, axis);
        if (size.struct_size < sizeof(VecopsDimensionConstraint) || size.kind > VECOPS_DIM_DYNAMIC ||
            (size.kind == VECOPS_DIM_DYNAMIC && size.alignment <= 0)) {
          return make_status(StatusCode::AbiMismatch, "kernel has an invalid size constraint");
        }
        if (tensor.strides != nullptr) {
          const auto& stride = strided_element(tensor.strides, tensor.dimension_constraint_stride, axis);
          if (stride.struct_size < sizeof(VecopsDimensionConstraint) || stride.kind > VECOPS_DIM_DYNAMIC ||
              (stride.kind == VECOPS_DIM_DYNAMIC && stride.alignment <= 0)) {
            return make_status(StatusCode::AbiMismatch, "kernel has an invalid stride constraint");
          }
        }
      }
    } else if (parameter.kind == VECOPS_VALUE_SCALAR) {
      if (parameter.constraint.scalar.struct_size < sizeof(VecopsScalarParameter)) {
        return make_status(StatusCode::AbiMismatch, "kernel has an invalid scalar constraint");
      }
    } else {
      return make_status(StatusCode::AbiMismatch, "kernel parameter has an unknown value kind");
    }
  }
  if (descriptor->num_dimension_relations && !descriptor->dimension_relations)
    return make_status(StatusCode::AbiMismatch, "kernel has no dimension relation table");
  auto valid_axis = [&](VecopsAxisRef ref) {
    if (ref.parameter >= descriptor->num_parameters || ref.stride > 1)
      return false;
    const auto& parameter = strided_element(descriptor->parameters, descriptor->parameter_stride, ref.parameter);
    return parameter.kind == VECOPS_VALUE_TENSOR && !parameter.constraint.tensor.optional &&
           parameter.constraint.tensor.rank >= 0 &&
           ref.axis < static_cast<std::uint32_t>(parameter.constraint.tensor.rank);
  };
  for (std::uint32_t index = 0; index < descriptor->num_dimension_relations; ++index) {
    const auto& relation = descriptor->dimension_relations[index];
    if (!valid_axis(relation.target) || !relation.count || !relation.expression)
      return make_status(StatusCode::AbiMismatch, "kernel has an invalid dimension relation");
    std::uint32_t depth = 0;
    for (const auto& node : std::span(relation.expression, relation.count)) {
      if (node.op == VECOPS_DIM_OP_LITERAL || (node.op == VECOPS_DIM_OP_AXIS && valid_axis(node.axis))) {
        ++depth;
      } else if (detail::is_dimension_binary(node.op) && depth >= 2) {
        --depth;
      } else {
        return make_status(StatusCode::AbiMismatch, "kernel has an invalid dimension expression");
      }
    }
    if (depth != 1)
      return make_status(StatusCode::AbiMismatch, "kernel has an invalid dimension expression");
  }
  return Status::success();
}

bool accepts_dimension(const VecopsDimensionConstraint& constraint, std::int64_t value) {
  if (constraint.struct_size < sizeof(VecopsDimensionConstraint))
    return false;
  switch (constraint.kind) {
  case VECOPS_DIM_ANY:
    return true;
  case VECOPS_DIM_CONST:
    return value == constraint.value;
  case VECOPS_DIM_DYNAMIC:
    return constraint.alignment > 0 && value >= constraint.lower_bound && value <= constraint.upper_bound &&
           value % constraint.alignment == 0;
  default:
    return false;
  }
}

Status validate_dimension_relations(const ArgumentMetadata& arguments, const VecopsKernelDescriptorV1& descriptor) {
  auto axis = [&](VecopsAxisRef ref) {
    const auto& tensor = std::get<TensorView>(arguments[ref.parameter]);
    return ref.stride ? tensor.strides[ref.axis] : tensor.sizes[ref.axis];
  };
  std::array<std::int64_t, 16> local;
  std::vector<std::int64_t> large;
  for (std::uint32_t index = 0; index < descriptor.num_dimension_relations; ++index) {
    const auto& relation = descriptor.dimension_relations[index];
    int64_t* stack = local.data();
    if (relation.count > local.size()) {
      large.resize(relation.count);
      stack = large.data();
    }
    std::size_t depth = 0;
    for (const auto& node : std::span(relation.expression, relation.count)) {
      if (node.op == VECOPS_DIM_OP_AXIS) {
        stack[depth++] = axis(node.axis);
      } else if (node.op == VECOPS_DIM_OP_LITERAL) {
        stack[depth++] = node.literal;
      } else {
        --depth;
        auto result = detail::dimension_binary(node.op, stack[depth - 1], stack[depth], "dimension expression");
        if (!result)
          return result.status();
        stack[depth - 1] = result.value();
      }
    }
    if (const auto& target = relation.target; axis(target) != stack[0]) {
      const auto& parameter = strided_element(descriptor.parameters, descriptor.parameter_stride, target.parameter);
      return make_status(StatusCode::InvalidArgument, std::string(parameter.name) +
                         (target.stride ? " stride[" : " shape[") + std::to_string(target.axis) +
                         "] must equal " + std::to_string(stack[0]));
    }
  }
  return Status::success();
}

Status validate_against_descriptor(const ArgumentMetadata& arguments, const VecopsKernelDescriptorV1& descriptor) {
  if (arguments.size() != descriptor.num_parameters) {
    return make_status(StatusCode::InvalidArgument, "argument count does not match the kernel specialization");
  }
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const auto& value = arguments[index];
    const auto& parameter = strided_element(descriptor.parameters, descriptor.parameter_stride, index);
    if (std::holds_alternative<std::monostate>(value)) {
      if (parameter.kind == VECOPS_VALUE_TENSOR && parameter.constraint.tensor.optional != 0) {
        continue;
      }
      return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " is not optional");
    }
    if (parameter.kind == VECOPS_VALUE_TENSOR) {
      const auto* tensor = std::get_if<TensorView>(&value);
      if (tensor == nullptr) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " must be a tensor");
      }
      const auto& constraint = parameter.constraint.tensor;
      if ((dtype_bit(tensor->dtype) & constraint.dtype_mask) == 0) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " dtype mismatch");
      }
      if ((constraint.device_type != 0 && tensor->device_type != constraint.device_type) ||
          (constraint.device_index >= 0 && tensor->device_index != constraint.device_index)) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " device mismatch");
      }
      if (tensor->sizes.size() != tensor->strides.size() ||
          tensor->sizes.size() > std::numeric_limits<std::uint32_t>::max() ||
          (constraint.rank >= 0 && tensor->sizes.size() != static_cast<std::size_t>(constraint.rank))) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " rank mismatch");
      }
      bool has_elements = true;
      for (const auto size : tensor->sizes) {
        if (size < 0) {
          return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " has a negative size");
        }
        if (size == 0)
          has_elements = false;
      }
      if (has_elements && tensor->data == nullptr) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " has no data");
      }
      const auto required_access = constraint.required_flags & (VECOPS_TENSOR_READ | VECOPS_TENSOR_WRITE);
      if ((tensor->flags & required_access) != required_access) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " access mismatch");
      }
      for (std::size_t axis = 0; axis < tensor->sizes.size(); ++axis) {
        if (constraint.sizes != nullptr &&
            !accepts_dimension(strided_element(constraint.sizes, constraint.dimension_constraint_stride, axis),
                               tensor->sizes[axis])) {
          return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " shape mismatch");
        }
        if (constraint.strides != nullptr &&
            !accepts_dimension(strided_element(constraint.strides, constraint.dimension_constraint_stride, axis),
                               tensor->strides[axis])) {
          return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " stride mismatch");
        }
      }
    } else {
      const auto* scalar = std::get_if<Scalar>(&value);
      if (scalar == nullptr || (dtype_bit(scalar->dtype) & parameter.constraint.scalar.dtype_mask) == 0) {
        return make_status(StatusCode::InvalidArgument, std::string(parameter.name) + " scalar mismatch");
      }
    }
  }
  return validate_dimension_relations(arguments, descriptor);
}

Status kernel_status(std::int32_t result, const VecopsError& error, std::string_view fallback) {
  if (result == VECOPS_STATUS_OK)
    return Status::success();
  std::string message(fallback);
  if (error.message != nullptr && error.message[0] != '\0')
    message = error.message;
  StatusCode code = StatusCode::ExecutionError;
  if (result >= VECOPS_STATUS_INVALID_ARGUMENT && result <= VECOPS_STATUS_INTERNAL_ERROR) {
    code = static_cast<StatusCode>(result);
  }
  return make_status(code, std::move(message));
}

} // namespace

LoadedModule::~LoadedModule() {
#if defined(__unix__) || defined(__APPLE__)
  if (handle_ != nullptr)
    dlclose(handle_);
#endif
}

Result<std::shared_ptr<LoadedModule>> LoadedModule::load(const std::filesystem::path& library_path) {
#if defined(__unix__) || defined(__APPLE__)
  dlerror();
  void* handle = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* error = dlerror();
    return make_status(StatusCode::LoadError, "failed to load " + library_path.string() + ": " +
                                                (error == nullptr ? "unknown dynamic-loader error" : error));
  }
  dlerror();
  auto* query = reinterpret_cast<VecopsKernelQueryFnV1>(dlsym(handle, VECOPS_KERNEL_QUERY_SYMBOL_V1));
  const char* symbol_error = dlerror();
  if (symbol_error != nullptr || query == nullptr) {
    std::string message = "kernel artifact does not export ";
    message += VECOPS_KERNEL_QUERY_SYMBOL_V1;
    if (symbol_error != nullptr)
      message += std::string(": ") + symbol_error;
    dlclose(handle);
    return make_status(StatusCode::AbiMismatch, std::move(message));
  }
  const auto* descriptor = query();
  auto descriptor_status = validate_descriptor(descriptor);
  if (!descriptor_status.ok()) {
    dlclose(handle);
    return descriptor_status;
  }
  auto module = std::shared_ptr<LoadedModule>(new LoadedModule(library_path, handle, descriptor));
  try {
    const auto host = platform::geometry();
    if (!descriptor->bind_platform || descriptor->bind_platform(&host) != VECOPS_STATUS_OK)
      return make_status(StatusCode::AbiMismatch, "kernel rejected host cache or isolation geometry");
  } catch (const std::exception& error) {
    return make_status(StatusCode::LoadError, error.what());
  }
  dlerror();
  auto plan_query = reinterpret_cast<VecopsKernelPlanQueryFnV1>(dlsym(handle, VECOPS_KERNEL_PLAN_QUERY_SYMBOL_V1));
  if (dlerror() == nullptr && plan_query != nullptr) {
    const auto* plan = plan_query();
    if (!plan || plan->struct_size < sizeof(VecopsKernelPlanDescriptorV1) || plan->abi_major != 1 ||
        (plan->supported && !plan->prepare))
      return make_status(StatusCode::AbiMismatch, "invalid source-kernel plan extension");
    if (plan->supported) module->plan_descriptor_ = plan;
  }
  return module;
#else
  (void)library_path;
  return make_status(StatusCode::LoadError, "dynamic loading is not implemented on this platform");
#endif
}

Result<std::shared_ptr<Executable>> Executable::load(const std::filesystem::path& library_path) {
  auto module = LoadedModule::load(library_path);
  if (!module)
    return module.status();
  return std::make_shared<Executable>(std::move(module).value());
}

std::string_view Executable::operator_name() const {
  return module_->descriptor().operator_name;
}

std::string_view Executable::specialization_key() const {
  return module_->descriptor().specialization_key;
}

Status Executable::can_invoke(const ArgumentMetadata& arguments) const {
  return validate_against_descriptor(arguments, module_->descriptor());
}

Result<VecopsWorkspaceRequirement> Executable::workspace_requirement(
    const ArgumentMetadata& arguments, const VecopsExecutionContext* context) const {
  auto status = can_invoke(arguments);
  if (!status.ok())
    return status;
  const auto workspace = module_->descriptor().workspace;
  if (workspace == nullptr)
    return VecopsWorkspaceRequirement{0, 1};
  CallFrame frame(arguments, nullptr, 0, context);
  VecopsWorkspaceRequirement requirement{};
  std::array<char, kErrorCapacity> message{};
  VecopsError error{
    .struct_size = sizeof(VecopsError),
    .code = VECOPS_STATUS_OK,
    .message = message.data(),
    .message_capacity = message.size(),
    .message_required = 0,
  };
  const auto result = workspace(&frame.abi(), &requirement, &error);
  message.back() = '\0';
  status = kernel_status(result, error, "kernel workspace query failed");
  if (!status.ok())
    return status;
  if (!std::has_single_bit(requirement.alignment))
    return make_status(StatusCode::InvalidArgument, "invalid kernel workspace alignment");
  return requirement;
}

Result<std::uint64_t> Executable::workspace_size(const ArgumentMetadata& arguments,
                                                  const VecopsExecutionContext* context) const {
  auto result = workspace_requirement(arguments, context);
  if (!result)
    return result.status();
  return result.value().bytes;
}

Status Executable::invoke(const ArgumentMetadata& arguments, void* workspace, std::uint64_t workspace_size,
                          const VecopsExecutionContext* context) const {
  auto required = workspace_requirement(arguments, context);
  if (!required)
    return required.status();
  const auto [bytes, alignment] = required.value();
  if (bytes > workspace_size || (bytes && workspace == nullptr)) {
    std::ostringstream stream;
    stream << "kernel requires " << bytes << " workspace bytes, but " << workspace_size << " were supplied";
    return make_status(StatusCode::InvalidArgument, stream.str());
  }
  if (bytes && reinterpret_cast<std::uintptr_t>(workspace) % alignment)
    return make_status(StatusCode::InvalidArgument, "kernel workspace base is under-aligned");
  CallFrame frame(arguments, workspace, workspace_size, context);
  return invoke_unchecked(frame.abi());
}

void clear_workspace_replay_cache() noexcept {
  for (auto& slot : eager_workspace_slots) slot.reset();
}

Status Executable::invoke_unchecked(const VecopsCall& call) const {
  std::array<char, kErrorCapacity> message{};
  VecopsError error{
    .struct_size = sizeof(VecopsError),
    .code = VECOPS_STATUS_OK,
    .message = message.data(),
    .message_capacity = message.size(),
    .message_required = 0,
  };
  std::optional<EagerWorkspaceCall> workspace;
  if (module_->descriptor().flags & VECOPS_KERNEL_WORKSPACE_REPLAY_V1) {
    try {
      workspace.emplace(module_, call);
    } catch (const std::exception&) {
      // Cache setup precedes all tensor work. Let the regular adapter take
      // the call and report any allocation failure of its own.
    }
  }
  const auto& invocation = workspace ? workspace->abi() : call;
  const auto result = module_->descriptor().run(&invocation, &error);
  message.back() = '\0';
  return kernel_status(result, error, "kernel execution failed");
}

Status Executable::invoke_prevalidated(const VecopsCall& call) const {
  return invoke_unchecked(call);
}

PreparedKernel::~PreparedKernel() { if (abi_.context && abi_.destroy) abi_.destroy(abi_.context); }
struct PreparedKernelLease::Record {
  std::atomic<unsigned> refs{1};
  std::shared_ptr<PreparedKernel> kernel;
  VecopsPreparedKernelV1 exported{};
};
PreparedKernelLease::PreparedKernelLease(std::shared_ptr<PreparedKernel> kernel) : record_(new Record) {
  record_->kernel = std::move(kernel);
  record_->exported = record_->kernel->abi();
  auto& abi = record_->exported;
  abi.context = record_;
  abi.bind = [](void* p, const VecopsCall* call, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.bind(inner.context, call, e);
  };
  abi.bind_prevalidated = [](void* p, const VecopsCall* call, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.bind_prevalidated(inner.context, call, e);
  };
  abi.replay = [](void* p, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.replay(inner.context, e);
  };
  if (abi.enter) abi.enter = [](void* p, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.enter(inner.context, e);
  };
  if (abi.run_lane) abi.run_lane = [](void* p, const VecopsTeamContextV1* team, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.run_lane(inner.context, team, e);
  };
  if (abi.run_lane_after_team_join) abi.run_lane_after_team_join = [](
      void* p, const VecopsTeamContextV1* team, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi();
    return inner.run_lane_after_team_join(inner.context, team, e);
  };
  if (abi.leave) abi.leave = [](void* p, uint32_t ok) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); inner.leave(inner.context, ok);
  };
  abi.destroy = [](void* p) {
    auto* record = static_cast<Record*>(p);
    if (record->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete record;
  };
  if (abi.activate_buffers) abi.activate_buffers = [](void* p, const VecopsKernelBufferBindingV1* b, size_t n,
                                                      const VecopsBufferOwnerV1* o, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi();
    return inner.activate_buffers(inner.context,b,n,o,e);
  };
  if (abi.suspend_buffers) abi.suspend_buffers = [](void* p, VecopsError* e) {
    const auto& inner = static_cast<Record*>(p)->kernel->abi(); return inner.suspend_buffers(inner.context,e);
  };
  abi.retain = [](void* p) { static_cast<Record*>(p)->refs.fetch_add(1, std::memory_order_relaxed); };
}
PreparedKernelLease::~PreparedKernelLease() { record_->exported.destroy(record_); }
const std::filesystem::path& PreparedKernelLease::artifact_path() const {
  return record_->kernel->artifact_path();
}
const VecopsPreparedKernelV1& PreparedKernelLease::abi() const noexcept { return record_->exported; }
std::shared_ptr<PreparedKernelLease> PreparedKernel::export_abi() {
  return std::make_shared<PreparedKernelLease>(shared_from_this());
}
Status PreparedKernel::bind(const VecopsCall& call) {
  std::array<char, kErrorCapacity> message{};
  VecopsError error{sizeof(VecopsError), 0, message.data(), message.size(), 0};
  return kernel_status(abi_.bind(abi_.context, &call, &error), error, "prepared kernel binding failed");
}
Status PreparedKernel::replay() {
  std::array<char, kErrorCapacity> message{};
  VecopsError error{sizeof(VecopsError), 0, message.data(), message.size(), 0};
  return kernel_status(abi_.replay(abi_.context, &error), error, "prepared kernel replay failed");
}
Result<std::shared_ptr<PreparedKernel>> Executable::prepare(const ArgumentMetadata& arguments,
                                                          const VecopsExecutionContext* context) const {
  auto status = can_invoke(arguments);
  if (!status.ok()) return status;
  CallFrame frame(arguments, nullptr, 0, context);
  return prepare_prevalidated(frame.abi());
}
Result<std::shared_ptr<PreparedKernel>> Executable::prepare_prevalidated(const VecopsCall& call) const {
  const auto* descriptor = module_->plan_descriptor();
  if (!descriptor) return make_status(StatusCode::NotApplicable, "artifact has no prepared kernel plan");
  VecopsPreparedKernelV1 result{};
  result.struct_size = sizeof(result);
  std::array<char, kErrorCapacity> message{};
  VecopsError error{sizeof(VecopsError), 0, message.data(), message.size(), 0};
  auto status = kernel_status(descriptor->prepare(&call, &result, &error), error, "kernel plan preparation failed");
  if (!status.ok()) return status;
  const bool has_lanes = result.enter || result.run_lane || result.leave;
  if (result.struct_size < offsetof(VecopsPreparedKernelV1, inplace_count) || result.abi_major != 1 ||
      !result.context || !result.bind || !result.bind_prevalidated || !result.replay || !result.destroy ||
      result.workers == 0 || (has_lanes && (!result.enter || !result.run_lane || !result.leave))) {
    if (result.context && result.destroy) result.destroy(result.context);
    return make_status(StatusCode::AbiMismatch, "invalid prepared kernel ABI");
  }
  if (result.struct_size >= sizeof(result) && result.inplace_count && !result.inplace) {
    result.destroy(result.context);
    return make_status(StatusCode::AbiMismatch, "null inplace contract table");
  }
  result.struct_size = sizeof(result);
  return std::make_shared<PreparedKernel>(module_, result);
}

} // namespace vecops::runtime
