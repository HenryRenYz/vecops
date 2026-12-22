// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file KernelCompiler.cpp
 * @brief Generate `vecops::spec` headers and stable ABI adapters for source kernels.
 *
 * This translation unit turns a fully bound KernelDef into a self-contained
 * C++ adapter project. It intentionally consumes `BoundKernel`, never raw
 * user metadata: named and anonymous compile-time values have already been
 * inferred and checked before code generation begins. Generated source owns
 * only its adapter objects; user `__kernel__` controls workspace allocation.
 */

#include "GeneratedUnits.h"
#include "vecops/execution/Parallel.h"
#include "vecops/runtime/Operator.h"
#include "vecops/runtime/Provider.h"

#include <atomic>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <system_error>

namespace vecops::compiler {
namespace {

namespace fs = std::filesystem;
using runtime::BoundKernel;
using runtime::ConstExpr;
using runtime::DType;
using runtime::DimensionDef;
using runtime::KernelDef;
using runtime::SpecializationType;
using runtime::TensorDef;
using runtime::TensorView;
using runtime::ValueDef;

std::atomic<std::uint64_t> next_attempt{0};

runtime::Status invalid(std::string message) {
  return runtime::Status(runtime::StatusCode::InvalidArgument, std::move(message));
}

std::string cpp_string(std::string_view value) {
  std::ostringstream output;
  output << '"';
  for (const unsigned char character : value) {
    switch (character) {
    case '\\':
      output << "\\\\";
      break;
    case '"':
      output << "\\\"";
      break;
    case '\n':
      output << "\\n";
      break;
    case '\r':
      output << "\\r";
      break;
    case '\t':
      output << "\\t";
      break;
    default:
      if (character < 0x20 || character >= 0x7f)
        output << "\\x" << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned>(character)
               << std::dec;
      else
        output << static_cast<char>(character);
    }
  }
  output << '"';
  return output.str();
}

std::string cpp_type(DType dtype) {
  switch (dtype) {
  case DType::Bool:
    return "bool";
  case DType::Int8:
    return "::vecops::int8_t";
  case DType::UInt8:
    return "::vecops::uint8_t";
  case DType::Int16:
    return "::vecops::int16_t";
  case DType::UInt16:
    return "::vecops::uint16_t";
  case DType::Int32:
    return "::vecops::int32_t";
  case DType::UInt32:
    return "::vecops::uint32_t";
  case DType::Int64:
    return "::vecops::int64_t";
  case DType::UInt64:
    return "::vecops::uint64_t";
  case DType::Float16:
    return "::vecops::float16_t";
  case DType::BFloat16:
    return "::vecops::bfloat16_t";
  case DType::Float32:
    return "::vecops::float32_t";
  case DType::Float64:
    return "::vecops::float64_t";
  case DType::Invalid:
    return "void";
  }
  return "void";
}

std::string read_file(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return {};
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::uint64_t hash_text(std::uint64_t hash, std::string_view text) {
  for (const unsigned char byte : text) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

std::string hex_hash(std::uint64_t value) {
  std::ostringstream output;
  output << std::hex << std::setw(16) << std::setfill('0') << value;
  return output.str();
}

std::int64_t resolve(const ConstExpr& expression, const BoundKernel& binding) {
  if (!expression.is_symbol())
    return expression.fixed_value();
  return std::get<std::int64_t>(binding.values.find(expression.symbol())->second);
}

std::int64_t resolved_dimension(const DimensionDef& definition, std::int64_t observed, const BoundKernel& binding) {
  if (definition.kind() == DimensionDef::Kind::Fixed)
    return definition.fixed_value();
  if (definition.kind() == DimensionDef::Kind::Symbol)
    return std::get<std::int64_t>(binding.values.find(definition.symbol())->second);
  return observed;
}

DType resolved_dtype(const TensorDef& definition, const TensorView& tensor, const BoundKernel& binding) {
  if (definition.dtype.dtype())
    return *definition.dtype.dtype();
  if (!definition.dtype.symbol().empty())
    return std::get<DType>(binding.values.find(definition.dtype.symbol())->second);
  return tensor.dtype;
}

std::string dynamic_meta_type(const DimensionDef& definition, const BoundKernel& binding) {
  const auto alignment = resolve(definition.alignment(), binding);
  const auto lower = resolve(definition.lower_bound(), binding);
  const auto upper = resolve(definition.upper_bound(), binding);
  if (alignment == 1 && lower == INT64_MIN && upper == INT64_MAX)
    return "::vecops::meta::Any";
  const auto lower_text = lower == INT64_MIN ? "::vecops::meta::kLoInf" : std::to_string(lower);
  const auto upper_text = upper == INT64_MAX ? "::vecops::meta::kHiInf" : std::to_string(upper);
  return "::vecops::meta::Dynamic<" + std::to_string(alignment) + ", " + lower_text + ", " + upper_text + ">";
}

// One axis contract drives both the adapter's runtime construction and
// the independent unit's type signature. Expression axes are checked at
// the ABI boundary; their observed values must not specialize the body.
struct AxisArgument {
  std::string type;
  std::string value;
};

AxisArgument axis_argument(const DimensionDef& definition, std::int64_t observed,
                           const BoundKernel& binding, const std::string& runtime_value) {
  if (definition.kind() == DimensionDef::Kind::Expression || definition.kind() == DimensionDef::Kind::Dynamic) {
    auto type = definition.kind() == DimensionDef::Kind::Expression ? "::vecops::meta::Any"
                                                                   : dynamic_meta_type(definition, binding);
    return {type, type + "{" + runtime_value + "}"};
  }
  const auto dimension = std::to_string(resolved_dimension(definition, observed, binding));
  return {"::vecops::meta::Const<" + dimension + ">", "::vecops::meta::cint<" + dimension + ">"};
}

constexpr std::string_view spec_headers = R"cpp(#include "vecops/CoreTypes.h"
#include "vecops/Meta.h"
)cpp";

std::string generate_spec(const KernelDef& definition, const BoundKernel& binding, nint_t parallelism) {
  std::ostringstream output;
  output << "#pragma once\n"
            "#ifdef VECOPS_DSL_STANDALONE_COMPUTE\n"
            "#error Standalone computation cannot include a specialization header\n"
            "#endif\n" << spec_headers << "\nnamespace vecops::spec {\n";
  output << "inline constexpr auto Parallelism = ::vecops::meta::cint<" << parallelism << ">;\n";
  for (const auto& [name, type] : definition.values()) {
    const auto& value = binding.values.at(name);
    if (type == SpecializationType::ConstInt)
      output << "inline constexpr auto " << name << " = ::vecops::meta::cint<" << std::get<std::int64_t>(value)
             << ">;\n";
    else
      output << "using " << name << " = " << cpp_type(std::get<DType>(value)) << ";\n";
  }
  std::set<std::string, std::less<>> emitted_dynamic_symbols;
  for (const auto& parameter : definition.parameters()) {
    const auto* tensor = std::get_if<TensorDef>(&parameter);
    if (tensor == nullptr)
      continue;
    for (const auto& dimension : tensor->shape) {
      if (dimension.kind() == DimensionDef::Kind::Dynamic && !dimension.symbol().empty() &&
          emitted_dynamic_symbols.insert(std::string(dimension.symbol())).second)
        output << "using " << dimension.symbol() << " = " << dynamic_meta_type(dimension, binding) << ";\n";
    }
    for (const auto& dimension : tensor->strides) {
      if (dimension.kind() == DimensionDef::Kind::Dynamic && !dimension.symbol().empty() &&
          emitted_dynamic_symbols.insert(std::string(dimension.symbol())).second)
        output << "using " << dimension.symbol() << " = " << dynamic_meta_type(dimension, binding) << ";\n";
    }
  }
  output << "} // namespace vecops::spec\n";
  return output.str();
}

std::string scalar_value(const ValueDef& definition, std::size_t index) {
  const auto value = "call->values[" + std::to_string(index) + "].value.scalar.value.";
  switch (definition.dtype) {
  case DType::Bool:
    return "(" + value + "u64 != 0)";
  case DType::Int8:
  case DType::Int16:
  case DType::Int32:
  case DType::Int64:
    return "static_cast<" + cpp_type(definition.dtype) + ">(" + value + "i64)";
  case DType::UInt8:
  case DType::UInt16:
  case DType::UInt32:
  case DType::UInt64:
    return "static_cast<" + cpp_type(definition.dtype) + ">(" + value + "u64)";
  case DType::Float16:
  case DType::BFloat16:
  case DType::Float32:
  case DType::Float64:
    return "static_cast<" + cpp_type(definition.dtype) + ">(" + value + "f64)";
  case DType::Invalid:
    return "{}";
  }
  return "{}";
}

void emit_constraints(std::ostringstream& output, std::string_view name, std::span<const DimensionDef> definitions,
                      std::span<const std::int64_t> observed, const BoundKernel& binding) {
  if (definitions.empty())
    return;
  output << "static constexpr VecopsDimensionConstraint " << name << "[] = {\n";
  for (std::size_t axis = 0; axis < definitions.size(); ++axis) {
    const auto& definition = definitions[axis];
    if (definition.kind() == DimensionDef::Kind::Dynamic) {
      const auto lower = resolve(definition.lower_bound(), binding);
      const auto upper = resolve(definition.upper_bound(), binding);
      const auto lower_text = lower == INT64_MIN ? "INT64_MIN" : std::to_string(lower);
      const auto upper_text = upper == INT64_MAX ? "INT64_MAX" : std::to_string(upper);
      output << "  {sizeof(VecopsDimensionConstraint), VECOPS_DIM_DYNAMIC, 0, " << lower_text << ", " << upper_text
             << ", " << resolve(definition.alignment(), binding) << "},\n";
    } else if (definition.kind() == DimensionDef::Kind::Expression) {
      output << "  {sizeof(VecopsDimensionConstraint), VECOPS_DIM_ANY, 0, 0, 0, 1},\n";
    } else {
      output << "  {sizeof(VecopsDimensionConstraint), VECOPS_DIM_CONST, "
             << resolved_dimension(definition, observed[axis], binding) << ", 0, 0, 1},\n";
    }
  }
  output << "};\n";
}

// Resolve symbols once when building the artifact. Runtime validation reads only
// numeric axis references and uses the same arithmetic as definition binding.
std::size_t emit_dimension_relations(std::ostringstream& output, const KernelDef& definition,
                                     const BoundKernel& binding) {
  using runtime::DimensionExpr;
  struct Axis {
    VecopsAxisRef reference;
    const DimensionDef* dimension;
  };
  std::vector<Axis> axes;
  std::map<std::string_view, VecopsAxisRef, std::less<>> named;
  for (std::size_t parameter = 0; parameter < definition.parameters().size(); ++parameter) {
    const auto* tensor = std::get_if<TensorDef>(&definition.parameters()[parameter]);
    if (!tensor || !std::holds_alternative<TensorView>(binding.arguments[parameter]))
      continue;
    auto collect = [&](std::span<const DimensionDef> dimensions, bool stride) {
      for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        const auto& dimension = dimensions[axis];
        const VecopsAxisRef ref{static_cast<std::uint32_t>(parameter), static_cast<std::uint32_t>(axis), stride};
        if (dimension.kind() == DimensionDef::Kind::Expression)
          axes.push_back({ref, &dimension});
        if (dimension.kind() == DimensionDef::Kind::Dynamic && !dimension.symbol().empty() &&
            !named.try_emplace(dimension.symbol(), ref).second)
          axes.push_back({ref, &dimension});
      }
    };
    collect(tensor->shape, false);
    collect(tensor->strides, true);
  }
  if (axes.empty())
    return 0;

  auto emit_ref = [&](VecopsAxisRef ref) {
    output << '{' << ref.parameter << ", " << ref.axis << ", " << ref.stride << '}';
  };
  for (std::size_t index = 0; index < axes.size(); ++index) {
    output << "static constexpr VecopsDimensionNode dimension_expr_" << index << "[] = {\n";
    auto emit_node = [&](std::uint32_t op, VecopsAxisRef ref, std::int64_t value) {
      output << "  {" << op << ", ";
      emit_ref(ref);
      output << ", " << (value == INT64_MIN ? "INT64_MIN" : std::to_string(value)) << "},\n";
    };
    const auto& dimension = *axes[index].dimension;
    if (dimension.kind() == DimensionDef::Kind::Dynamic) {
      emit_node(VECOPS_DIM_OP_AXIS, named.find(dimension.symbol())->second, 0);
    } else {
      for (const auto& node : dimension.expression().nodes()) {
        if (node.op == DimensionExpr::Op::RuntimeSymbol) {
          emit_node(VECOPS_DIM_OP_AXIS, named.at(node.symbol), 0);
        } else if (node.op == DimensionExpr::Op::ConstSymbol) {
          emit_node(VECOPS_DIM_OP_LITERAL, {}, std::get<std::int64_t>(binding.values.at(node.symbol)));
        } else {
          emit_node(static_cast<std::uint32_t>(node.op), {}, node.value);
        }
      }
    }
    output << "};\n";
  }
  output << "static constexpr VecopsDimensionRelation dimension_relations[] = {\n";
  for (std::size_t index = 0; index < axes.size(); ++index) {
    output << "  {";
    emit_ref(axes[index].reference);
    const auto& dimension = *axes[index].dimension;
    const auto count = dimension.kind() == DimensionDef::Kind::Dynamic ? 1 : dimension.expression().nodes().size();
    output << ", " << count << ", dimension_expr_" << index << "},\n";
  }
  output << "};\n";
  return axes.size();
}

constexpr std::string_view adapter_headers = R"cpp(#include "vecops/runtime/KernelAbi.h"
#include "vecops/runtime/KernelPlanAbi.h"
#include "vecops/platform/Geometry.h"
#include "vecops/execution/VectorLength.h"
#include "vecops/tensor/Tensor.h"
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
)cpp";

constexpr std::string_view streaming_policy = R"cpp(#if defined(__ARM_FEATURE_SME) && !defined(VECOPS_SVE_INLINE_MATH_SPECIALS)
#define VECOPS_SVE_INLINE_MATH_SPECIALS 1
#endif
)cpp";

// Keep translation-unit semantics for arbitrary include search, injected
// flags (e.g. LTO/instrumentation), custom toolchains and plugins.
bool split_policy(const KernelBuildRequest& request) {
  if (!request.compile_options.empty() || !request.include_directories.empty() ||
      request.toolchain.toolchain_file || !request.cmake_cache_variables.empty())
    return false;
  for (const auto& flag : request.generated_compile_options)
    if (flag != "-ffp-contract=off")
      return false;
  for (const auto* name : {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CXXFLAGS", "CPPFLAGS",
                           "CMAKE_TOOLCHAIN_FILE", "GCC_EXEC_PREFIX", "COMPILER_PATH"}) {
    const auto& env = request.toolchain.environment;
    if (auto it = env.find(name); it != env.end() && !it->second.empty())
      return false;
  }
  return true;
}

bool supported_signature(const KernelDef& definition, const BoundKernel& binding) {
  bool tensor = false;
  for (std::size_t i = 0; i < definition.parameters().size(); ++i) {
    if (std::holds_alternative<TensorDef>(definition.parameters()[i])) {
      if (!std::holds_alternative<TensorView>(binding.arguments[i]))
        return false;
      tensor = true;
    }
  }
  return tensor;
}

// Only the emitter owns these fences. Preserve scratch, preflight,
// scheduling, alias contracts and every parameter declaration in the shell.
struct ComputeUnit {
  std::string declarations;
  std::string_view body;
  std::string_view data_arguments;
  bool concrete = false;
};

ComputeUnit split_compute(std::string_view source, bool grid, const KernelDef& definition) {
  constexpr std::string_view open = " { // vecops-compute-v1\n";
  constexpr std::string_view close = "\n} // vecops-end-compute\n";
  const auto begin = source.find(open);
  const auto end = source.find(close);
  if (begin == source.npos || end == source.npos || end <= begin ||
      source.find(open, begin + open.size()) != source.npos ||
      source.find(close, end + close.size()) != source.npos)
    return {};
  const auto line = source.rfind('\n', begin);
  const auto name = grid ? "void __vecops_dsl_resident_lane__(" : "void __kernel__(";
  if (line == source.npos)
    return {};
  // Capacity, preflight, serial dispatch and inplace contracts live after
  // the implementation. Only the adapter may depend on that suffix.
  const auto suffix = source.substr(end + close.size());
  if (!suffix.starts_with("// vecops-adapter-only-v1\n"))
    return {};
  std::string_view data_arguments;
  const auto entry = source.substr(line + 1, begin - line - 1);
  // A closed grid program already has a concrete ABI. Its caller binds
  // descriptors and performs dispatch in the adapter, not in this unit.
  const bool concrete = grid && entry.starts_with("void __vecops_dsl_grid_program__(");
  if (concrete) {
    if (!suffix.starts_with("// vecops-adapter-only-v1\n// vecops-grid-program-v1\n"))
      return {};
  } else if (entry.starts_with("void __vecops_dsl_compute__(")) {
    constexpr std::string_view marker = "// vecops-data-arguments-v1 ";
    auto mask = suffix.substr(suffix.find('\n') + 1);
    if (!mask.starts_with(marker))
      return {};
    mask.remove_prefix(marker.size());
    data_arguments = mask.substr(0, mask.find('\n'));
    if (data_arguments.size() != definition.parameters().size() ||
        data_arguments.find_first_not_of("01") != mask.npos || data_arguments.find('1') == mask.npos)
      return {};
    for (std::size_t i = 0; i < data_arguments.size(); ++i)
      if (data_arguments[i] == '1' && !std::holds_alternative<TensorDef>(definition.parameters()[i]))
        return {};
  } else if (!entry.starts_with(name)) {
    return {};
  }
  std::string declarations(source.substr(0, begin));
  declarations += ";\n";
  declarations.append(suffix);
  return {std::move(declarations), source.substr(0, end + close.size()), data_arguments, concrete};
}

std::string generate_adapter(const fs::path& kernel_file, const KernelDef& definition, const BoundKernel& binding,
                             const ComputeUnit& unit, std::ostringstream& instances, bool grid) {
  const auto& declarations = unit.declarations;
  const bool instantiate_compute = !declarations.empty() && !unit.concrete;
  std::ostringstream output;
  output << "#include \"vecops_spec.h\"\n" << adapter_headers << '\n';
  if (declarations.empty())
    output << "#include " << cpp_string(fs::absolute(kernel_file).lexically_normal().string());
  else
    output << declarations;
  output
    << "\n#include \"vecops/execution/WorkspaceContext.h\"\n"
       "#include \"vecops/execution/SourceKernelPlan.h\"\n"
       "#if defined(VECOPS_DSL_SCRATCH_PLAN)\n"
       "#include \"vecops/execution/SourceWorkspacePlan.h\"\n"
       "#endif\n\n"
       "namespace {\n"
       "void set_error(VecopsError* error, int code, const char* message) {\n"
       "  if (!error || error->struct_size < sizeof(VecopsError)) return;\n"
       "  error->code = code; const auto size = std::strlen(message); error->message_required = size + 1;\n"
       "  if (!error->message || error->message_capacity == 0) return;\n"
       "  const auto copied = std::min(size, error->message_capacity - 1);\n"
       "  std::memcpy(error->message, message, copied); error->message[copied] = '\\0';\n"
       "}\n"
       "#if defined(VECOPS_DSL_SCRATCH_PLAN)\n"
       "template <typename... Args>\n"
       "VECOPS_NOINLINE void execute_workspace_kernel(::vecops::execution::WorkspaceContext& workspace, Args&&... args) {\n"
       "  __kernel__(workspace, std::forward<Args>(args)...);\n"
       "}\n"
       "#endif\n"
       "template <typename Setup, typename... Args>\n"
       "void invoke_source_kernel(const VecopsCall* call, VecopsPreparedKernelV1* prepared, const char* recipe, Setup&& setup, Args&&... args) {\n"
       "  const auto* supplied_provider = call->context && call->context->struct_size >=\n"
       "    offsetof(VecopsExecutionContext, workspace_provider)+sizeof(void*) ? call->context->workspace_provider : nullptr;\n"
       "  const ::vecops::execution::WorkspaceProviderScope provider_scope(supplied_provider);\n"
       "#if defined(VECOPS_KERNEL_SVE_BYTES) || defined(VECOPS_KERNEL_SME_BYTES)\n"
       "#if defined(VECOPS_KERNEL_SVE_BYTES)\n"
       "  constexpr auto kernel_sve_bytes = VECOPS_KERNEL_SVE_BYTES;\n"
       "#else\n"
       "  constexpr auto kernel_sve_bytes = 0;\n"
       "#endif\n"
       "#if defined(VECOPS_KERNEL_SME_BYTES)\n"
       "  constexpr auto kernel_sme_bytes = VECOPS_KERNEL_SME_BYTES;\n"
       "#else\n"
       "  constexpr auto kernel_sme_bytes = 0;\n"
       "#endif\n"
       "  ::vecops::execution::require_current_thread_vector_lengths(\n"
       "    {kernel_sve_bytes, kernel_sme_bytes});\n"
       "#endif\n"
       "#if defined(VECOPS_RECORDABLE_KERNEL)\n"
       "  ::vecops::execution::source_plan_details::launch<static_cast<::vecops::nint_t>(::vecops::spec::Parallelism)>(\n"
       "    call, prepared, [](auto& builder, auto... inputs) { __kernel__(builder, inputs...); }, args...);\n"
       "#elif defined(VECOPS_DSL_SCRATCH_PLAN)\n"
       "  ::vecops::execution::source_plan_details::launch_workspace(call, prepared, recipe,\n"
       "    vecops_dsl_inplace_contracts, std::forward<Setup>(setup),\n"
       "    [](auto& workspace, const auto&... inputs) { __vecops_dsl_scratch__(workspace, inputs...); },\n"
       "    [](auto& workspace, const auto&... inputs) { execute_workspace_kernel(workspace, inputs...); }, args...);\n"
       "#elif defined(VECOPS_KERNEL_EXECUTION_CONTEXT)\n"
       "  __kernel__(call->context, std::forward<Args>(args)...);\n"
       "#else\n"
       "  if constexpr (requires(::vecops::execution::WorkspaceContext& workspace) {\n"
       "                  __kernel__(workspace, std::forward<Args>(args)...); }) {\n"
       "    ::vecops::execution::WorkspaceContext workspace(\n"
       "      recipe, call->workspace, static_cast<::vecops::nint_t>(call->workspace_size), nullptr, 0, call->context);\n"
       "    std::forward<Setup>(setup)(workspace);\n"
       "    __kernel__(workspace, std::forward<Args>(args)...);\n"
       "  } else {\n"
       "    static_assert(requires { __kernel__(std::forward<Args>(args)...); },\n"
       "                  \"__kernel__ parameters do not match the KernelDef\");\n"
       "    __kernel__(std::forward<Args>(args)...);\n"
       "  }\n"
       "#endif\n"
       "}\n";

  std::size_t tensor_ordinal = 0;
  for (std::size_t index = 0; index < definition.parameters().size(); ++index) {
    const auto* tensor_def = std::get_if<TensorDef>(&definition.parameters()[index]);
    if (tensor_def == nullptr)
      continue;
    if (const auto* tensor = std::get_if<TensorView>(&binding.arguments[index])) {
      emit_constraints(output, "sizes_" + std::to_string(tensor_ordinal), tensor_def->shape, tensor->sizes, binding);
      emit_constraints(output, "strides_" + std::to_string(tensor_ordinal), tensor_def->strides, tensor->strides,
                       binding);
    }
    ++tensor_ordinal;
  }

  output << "static const VecopsParameterDescriptor parameters[] = {\n";
  tensor_ordinal = 0;
  for (std::size_t index = 0; index < definition.parameters().size(); ++index) {
    if (const auto* tensor_def = std::get_if<TensorDef>(&definition.parameters()[index])) {
      const auto* tensor = std::get_if<TensorView>(&binding.arguments[index]);
      if (tensor == nullptr) {
        output << "  {sizeof(VecopsParameterDescriptor), VECOPS_VALUE_TENSOR, " << cpp_string(tensor_def->name)
               << ", {.tensor={sizeof(VecopsTensorParameter), 0, " << tensor_def->device_type << ", "
               << tensor_def->device_index << ", -1, 1, sizeof(VecopsDimensionConstraint), nullptr, nullptr, "
               << (tensor_def->readable() && tensor_def->writable() ? "VECOPS_TENSOR_READ | VECOPS_TENSOR_WRITE"
                   : tensor_def->writable()                         ? "VECOPS_TENSOR_WRITE"
                                                                    : "VECOPS_TENSOR_READ")
               << "}}},\n";
      } else {
        const auto dtype_mask = runtime::dtype_bit(resolved_dtype(*tensor_def, *tensor, binding));
        const auto rank = tensor_def->shape.size();
        const auto size_pointer = rank == 0 ? "nullptr" : "sizes_" + std::to_string(tensor_ordinal);
        const auto stride_pointer = rank == 0 ? "nullptr" : "strides_" + std::to_string(tensor_ordinal);
        output << "  {sizeof(VecopsParameterDescriptor), VECOPS_VALUE_TENSOR, " << cpp_string(tensor_def->name)
               << ", {.tensor={sizeof(VecopsTensorParameter), " << dtype_mask << "ULL, " << tensor_def->device_type
               << ", " << tensor_def->device_index << ", " << rank << ", 0, sizeof(VecopsDimensionConstraint), "
               << size_pointer << ", " << stride_pointer << ", "
               << (tensor_def->readable() && tensor_def->writable() ? "VECOPS_TENSOR_READ | VECOPS_TENSOR_WRITE"
                   : tensor_def->writable()                         ? "VECOPS_TENSOR_WRITE"
                                                                    : "VECOPS_TENSOR_READ")
               << "}}},\n";
      }
      ++tensor_ordinal;
    } else {
      const auto& scalar = std::get<ValueDef>(definition.parameters()[index]);
      output << "  {sizeof(VecopsParameterDescriptor), VECOPS_VALUE_SCALAR, " << cpp_string(scalar.name)
             << ", {.scalar={sizeof(VecopsScalarParameter), " << runtime::dtype_bit(scalar.dtype) << "ULL}}},\n";
    }
  }
  output << "};\n\n";
  const auto relation_count = emit_dimension_relations(output, definition, binding);
  output << "int32_t workspace(const VecopsCall*, VecopsWorkspaceRequirement* requirement, VecopsError*) {\n"
            "  if (!requirement) return VECOPS_STATUS_INVALID_ARGUMENT; *requirement = {0, 1}; return VECOPS_STATUS_OK;\n"
            "}\n"
            "int32_t dispatch(const VecopsCall* call, VecopsError* error, VecopsPreparedKernelV1* prepared) {\n"
            "#if !defined(VECOPS_RECORDABLE_KERNEL) && !defined(VECOPS_DSL_SCRATCH_PLAN)\n"
            "  if (prepared) return VECOPS_STATUS_NOT_APPLICABLE;\n"
            "#endif\n"
            "  if (!call || call->struct_size < sizeof(VecopsCall) || call->num_values != "
         << definition.parameters().size()
         << " || !call->values) { set_error(error, VECOPS_STATUS_INVALID_ARGUMENT, \"invalid call frame\"); return "
            "VECOPS_STATUS_INVALID_ARGUMENT; }\n"
            "  try {\n";

  std::vector<std::string> axis_observations;
  std::set<std::string, std::less<>> observed_symbols;
  auto integer_text = [](std::int64_t value) {
    if (value == INT64_MIN)
      return std::string{"INT64_MIN"};
    if (value == INT64_MAX)
      return std::string{"INT64_MAX"};
    return std::to_string(value);
  };
  for (std::size_t index = 0; index < definition.parameters().size(); ++index) {
    const auto* tensor_def = std::get_if<TensorDef>(&definition.parameters()[index]);
    if (tensor_def == nullptr || !std::holds_alternative<TensorView>(binding.arguments[index]))
      continue;
    auto observe_dimensions = [&](std::span<const DimensionDef> dimensions, std::string_view member) {
      for (std::size_t axis = 0; axis < dimensions.size(); ++axis) {
        const auto& dimension = dimensions[axis];
        if (dimension.kind() != DimensionDef::Kind::Dynamic)
          continue;
        if (!dimension.symbol().empty() && !observed_symbols.emplace(dimension.symbol()).second)
          continue;
        const auto expression = "call->values[" + std::to_string(index) + "].value.tensor." + std::string(member) +
                                "[" + std::to_string(axis) + "]";
        axis_observations.push_back(
          "      {::vecops::execution::AxisContract::Kind::Dynamic, 0, " +
          std::to_string(resolve(dimension.alignment(), binding)) + ", " +
          integer_text(resolve(dimension.lower_bound(), binding)) + ", " +
          integer_text(resolve(dimension.upper_bound(), binding)) + ", " + expression + ", " +
          integer_text(resolve(dimension.upper_bound(), binding)) + "},\n");
      }
    };
    observe_dimensions(tensor_def->shape, "sizes");
    observe_dimensions(tensor_def->strides, "strides");
  }

  std::vector<std::string> arguments;
  std::string tensor_types, parameter_types;
  for (std::size_t index = 0; index < definition.parameters().size(); ++index) {
    if (const auto* tensor_def = std::get_if<TensorDef>(&definition.parameters()[index])) {
      const auto* tensor = std::get_if<TensorView>(&binding.arguments[index]);
      if (tensor == nullptr) {
        arguments.emplace_back("::vecops::tensor::nullopt");
        continue;
      }
      const auto local = "arg_" + std::to_string(index);
      const auto view = "view_" + std::to_string(index);
      const auto element = std::string(tensor_def->writable() ? "" : "const ") +
                           cpp_type(resolved_dtype(*tensor_def, *tensor, binding));
      std::ostringstream make, signature;
      make << "::vecops::tensor::make_tensor(reinterpret_cast<" << element
           << "*>(" << view << ".byte_offset ? static_cast<std::byte*>(" << view << ".data) + " << view
           << ".byte_offset : static_cast<std::byte*>(" << view << ".data))";
      signature << "::vecops::tensor::Tensor<" << element;
      auto axes = [&](const auto& dimensions, const auto& observed, const char* field,
                      const char* factory, const char* type) {
        make << ", ::vecops::tensor::" << factory << "(";
        signature << ", ::vecops::tensor::" << type << "<";
        for (std::size_t i = 0; i < dimensions.size(); ++i) {
          auto axis = axis_argument(dimensions[i], observed[i], binding,
                                    view + "." + field + "[" + std::to_string(i) + "]");
          make << (i ? ", " : "") << axis.value;
          signature << (i ? ", " : "") << axis.type;
        }
        make << ")";
        signature << ">";
      };
      axes(tensor_def->shape, tensor->sizes, "sizes", "make_shape", "Shape");
      axes(tensor_def->strides, tensor->strides, "strides", "make_strides", "Strides");
      output << "    const auto& " << view << " = call->values[" << index << "].value.tensor;\n"
             << "    auto " << local << " = " << make.str() << ");\n";
      if (!declarations.empty())
        output << "    static_assert(std::is_same_v<decltype(" << local << "), " << signature.str() << ">>);\n";
      if (instantiate_compute) {
        const auto type = "VecopsTensorArg" + std::to_string(index);
        const auto projected = !unit.data_arguments.empty() && unit.data_arguments[index] == '1';
        instances << "using " << type << " = "
                  << (projected ? "::vecops_dsl::DataArgument<" + element : signature.str()) << ">;\n";
        tensor_types += (tensor_types.empty() ? "" : ", ") + type;
        parameter_types += ", " + type;
      }
      arguments.push_back(local);
    } else {
      if (instantiate_compute)
        parameter_types += ", " + cpp_type(std::get<ValueDef>(definition.parameters()[index]).dtype);
      arguments.push_back(scalar_value(std::get<ValueDef>(definition.parameters()[index]), index));
    }
  }
  if (instantiate_compute) {
    auto instantiate = [&](const char* name, std::string_view extra) {
      instances << "template void " << name << '<' << tensor_types
                << ">(::vecops::execution::WorkspaceContext&" << extra << parameter_types << ");\n";
    };
    const auto entry = unit.data_arguments.empty()
                         ? (grid ? "__vecops_dsl_resident_lane__" : "__kernel__")
                         : "__vecops_dsl_compute__";
    instantiate(entry, grid ? ", const ::vecops::execution::GridInvocation&" : "");
  }
  output << "    if (call->workspace_size > static_cast<uint64_t>(std::numeric_limits<::vecops::nint_t>::max())) {\n"
            "      set_error(error, VECOPS_STATUS_INVALID_ARGUMENT, \"workspace exceeds the host address space\");\n"
            "      return VECOPS_STATUS_INVALID_ARGUMENT;\n"
            "    }\n"
         << "    invoke_source_kernel(call, prepared, " << cpp_string(definition.name())
         << ", ::vecops::execution::WorkspaceAxes{std::array<::vecops::execution::AxisContract, "
         << axis_observations.size() << ">{{\n";
  for (const auto& observation : axis_observations)
    output << observation;
  output << "    }}}";
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    output << ", " << arguments[index];
  }
  output
    << ");\n    return VECOPS_STATUS_OK;\n"
       "  } catch (const std::exception& exception) {\n"
       "    set_error(error, VECOPS_STATUS_EXECUTION_ERROR, exception.what()); return VECOPS_STATUS_EXECUTION_ERROR;\n"
       "  } catch (...) {\n"
       "    set_error(error, VECOPS_STATUS_EXECUTION_ERROR, \"kernel threw an unknown exception\"); return "
       "VECOPS_STATUS_EXECUTION_ERROR;\n"
       "  }\n"
       "}\n"
       "int32_t run(const VecopsCall* call, VecopsError* error) { return dispatch(call, error, nullptr); }\n"
       "int32_t prepare_plan(const VecopsCall* call, VecopsPreparedKernelV1* output, VecopsError* error) {\n"
       "  if (!output || output->struct_size < offsetof(VecopsPreparedKernelV1, inplace_count)) return VECOPS_STATUS_INVALID_ARGUMENT;\n"
       "  return dispatch(call, error, output);\n"
       "}\n"
       "const VecopsKernelPlanDescriptorV1 plan_descriptor{sizeof(VecopsKernelPlanDescriptorV1), 1,\n"
       "#if defined(VECOPS_RECORDABLE_KERNEL) || defined(VECOPS_DSL_SCRATCH_PLAN)\n"
       "  1,\n"
       "#else\n"
       "  0,\n"
       "#endif\n"
       "  0, prepare_plan};\n"
       "const VecopsKernelDescriptorV1 descriptor = {\n"
       "  sizeof(VecopsKernelDescriptorV1), VECOPS_KERNEL_ABI_VERSION_MAJOR, VECOPS_KERNEL_ABI_VERSION_MINOR,\n  "
    << cpp_string(definition.name()) << ", " << cpp_string(binding.specialization_key) << ", "
    << definition.parameters().size()
    << ", sizeof(VecopsParameterDescriptor), parameters, workspace, run,\n"
       "#if defined(VECOPS_DSL_SCRATCH_PLAN)\n"
       "  VECOPS_KERNEL_WORKSPACE_REPLAY_V1,\n"
       "#else\n"
       "  0,\n"
       "#endif\n"
    << "  " << relation_count << ", " << (relation_count ? "dimension_relations" : "nullptr") << ", ::vecops::platform::bind_geometry\n};\n"
       "} // namespace\n\n"
       "extern \"C\" VECOPS_RUNTIME_EXPORT const VecopsKernelDescriptorV1* vecops_kernel_query_v1() {\n"
       "  return &descriptor;\n"
       "}\n"
       "extern \"C\" VECOPS_RUNTIME_EXPORT const VecopsKernelPlanDescriptorV1* vecops_kernel_plan_query_v1() {\n"
       "  return &plan_descriptor;\n"
       "}\n";
  return output.str();
}

runtime::Status write_file(const fs::path& path, const std::string& contents) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output)
    return invalid("cannot write generated file: " + path.string());
  output << contents;
  output.close();
  if (!output)
    return invalid("failed while writing generated file: " + path.string());
  return runtime::Status::success();
}

} // namespace

std::string Compiler::dsl_header_prefix(bool streaming) {
  std::string prefix(spec_headers);
  prefix += adapter_headers;
  prefix += "#include \"vecops/execution/WorkspaceContext.h\"\n";
  // The generated source sets this policy after WorkspaceContext.h.
  // That header can already have included the vector API.
  if (streaming)
    prefix += streaming_policy;
  // Only invariant headers. SourceWorkspacePlan.h observes grid and
  // leader macros supplied by each individual program and must stay out.
  prefix += R"cpp(#include "vecops/execution/Atomic.h"
#include "vecops/execution/KernelSupport.h"
#include "vecops/execution/KernelPacking.h"
#include "vecops/execution/SourceWorkspaceState.h"
)cpp";
  return prefix;
}

runtime::Result<std::shared_ptr<runtime::Executable>> Compiler::compile_kernel(const fs::path& kernel_file,
                                                                               const runtime::KernelDef& definition,
                                                                               const runtime::KernelCall& call) const {
  if (!kernel_config_)
    return invalid("compile_kernel requires Compiler(KernelCompilerConfig)");
  if (!fs::is_regular_file(kernel_file))
    return invalid("kernel source does not exist: " + kernel_file.string());
  if (kernel_config_->work_directory.empty())
    return invalid("KernelCompilerConfig.work_directory is required");

  auto binding = runtime::bind_kernel_call(definition, call);
  if (!binding)
    return binding.status();
  const auto source = read_file(kernel_file);
  std::uint64_t fingerprint = UINT64_C(14695981039346656037);
  fingerprint = hash_text(fingerprint, definition.canonical());
  fingerprint = hash_text(fingerprint, source);
  const auto parallelism = vecops::execution::max_parallelism();
  auto bound = std::move(binding).value();
  bound.specialization_key += ";$Parallelism=i:" + std::to_string(parallelism);
  auto definition_owner = std::make_shared<runtime::KernelDef>(definition);
  auto instantiation = std::make_shared<runtime::BoundKernelRecipe::SourceInstantiation>(
    runtime::BoundKernelRecipe::SourceInstantiation{kernel_file, definition_owner, std::move(bound), parallelism});
  runtime::BoundKernelRecipe recipe{"direct-source-kernel", instantiation->binding.specialization_key,
                                    "direct-source-kernel;source=" + hex_hash(fingerprint) + ";" +
                                      instantiation->binding.specialization_key,
                                    std::move(instantiation)};
  return compile_kernel(recipe);
}

runtime::Result<std::shared_ptr<runtime::Executable>>
Compiler::compile_kernel(const runtime::BoundKernelRecipe& recipe) const {
  if (recipe.source == nullptr || recipe.source->definition == nullptr)
    return invalid("bound recipe does not carry a source kernel instantiation");
  const std::array recipes{recipe};
  auto results = compile_kernels(recipes);
  return std::move(results.front());
}

std::vector<runtime::Result<std::shared_ptr<runtime::Executable>>>
Compiler::compile_kernels(std::span<const runtime::BoundKernelRecipe> recipes, std::size_t parallel_jobs) const {
  using ExecutableResult = runtime::Result<std::shared_ptr<runtime::Executable>>;
  std::vector<ExecutableResult> results;
  if (recipes.empty())
    return results;

  auto fail_all = [&](runtime::Status status) {
    results.clear();
    results.reserve(recipes.size());
    for (std::size_t index = 0; index < recipes.size(); ++index)
      results.emplace_back(status);
    return results;
  };
  if (runtime::artifact_read_only())
    return fail_all(runtime::missing_prepared_artifact(recipes.front(), "compiler entry is disabled"));
  if (!kernel_config_)
    return fail_all(invalid("compile_kernels requires Compiler(KernelCompilerConfig)"));
  if (kernel_config_->work_directory.empty())
    return fail_all(invalid("KernelCompilerConfig.work_directory is required"));

  std::uint64_t batch_fingerprint = UINT64_C(14695981039346656037);
  runtime::BuildInputValidator::Stage before_build;
  for (const auto& recipe : recipes) {
    if (recipe.source == nullptr || recipe.source->definition == nullptr)
      return fail_all(invalid("bound recipe does not carry a source kernel instantiation"));
    if (!fs::is_regular_file(recipe.source->kernel_file))
      return fail_all(invalid("kernel source does not exist: " + recipe.source->kernel_file.string()));
    for (const auto& unit : recipe.source->translation_units)
      if (!fs::is_regular_file(unit))
        return fail_all(invalid("kernel translation unit does not exist: " + unit.string()));
    if (!recipe.source->validate_inputs.validate(before_build))
      return fail_all(invalid("kernel build inputs changed after elaboration; recreate the kernel"));
    batch_fingerprint = hash_text(batch_fingerprint, recipe.artifact_key);
  }

  std::error_code error;
  fs::create_directories(kernel_config_->work_directory, error);
  if (error)
    return fail_all(invalid("cannot create compiler work directory: " + error.message()));
  fs::path attempt;
  const auto batch_identity = hex_hash(batch_fingerprint);
  for (std::size_t retry = 0; retry < 1024; ++retry) {
    error.clear();
    const auto candidate =
      kernel_config_->work_directory /
      ("kernel-batch-" + batch_identity + "-" + std::to_string(next_attempt.fetch_add(1, std::memory_order_relaxed)));
    if (fs::create_directory(candidate, error)) {
      attempt = candidate;
      break;
    }
    if (error && error != std::errc::file_exists)
      return fail_all(invalid("cannot create compiler batch directory: " + error.message()));
  }
  if (attempt.empty())
    return fail_all(invalid("cannot allocate a unique compiler batch directory"));

  KernelBuildBatchRequest batch;
  batch.build_directory = attempt / "build";
  batch.tasks.reserve(recipes.size());
  const auto common = kernel_build_request();
  detail::GeneratedUnits generated;
  for (std::size_t index = 0; index < recipes.size(); ++index) {
    const auto& recipe = recipes[index];
    const auto& source = *recipe.source;
    std::uint64_t fingerprint = UINT64_C(14695981039346656037);
    fingerprint = hash_text(fingerprint, source.binding.specialization_key);
    fingerprint = hash_text(fingerprint, source.definition->canonical());
    const auto source_text = read_file(source.kernel_file);
    fingerprint = hash_text(fingerprint, source_text);
    if (!source.translation_units.empty())
      fingerprint = hash_text(fingerprint, recipe.artifact_key);
    const auto identity = hex_hash(fingerprint);

    const auto input_directory = attempt / "tasks" / std::to_string(index) / "input";
    fs::create_directories(input_directory, error);
    if (error)
      return fail_all(invalid("cannot create generated input directory: " + error.message()));
    auto status = write_file(input_directory / "vecops_spec.h",
                             generate_spec(*source.definition, source.binding, source.parallelism));
    if (!status.ok())
      return fail_all(std::move(status));
    auto request = common;
    request.target_name = "vecops_kernel_" + identity + "_" + std::to_string(index);
    request.output_name = "vecops_kernel_" + identity;
    if (parallel_jobs != 0)
      request.toolchain.parallel_jobs = parallel_jobs;
    request.sources = {input_directory / "vecops_adapter.cpp"};
    const bool grid = source_text.find("#define VECOPS_DSL_RESIDENT_GRID_PLAN 1\n") != std::string::npos;
    ComputeUnit unit;
    const auto jobs = request.toolchain.parallel_jobs;
    // Spare slots accelerate a single JIT. Prefer module-level parallelism
    // for saturated batches. External sources keep their exact include site.
    if (jobs > recipes.size() && !source.generated_source_root.empty() && source.translation_units.empty() &&
        source.validate_inputs && !request.toolchain.configuration_identity.empty() && split_policy(request) &&
        source_text.starts_with("// compiler environment: ") &&
        source_text.find("#define VECOPS_DSL_SCRATCH_PLAN 1\n") != std::string::npos &&
        source_text.find(streaming_policy) == std::string::npos &&
        supported_signature(*source.definition, source.binding)) {
      unit = split_compute(source_text, grid, *source.definition);
    }
    const auto& declarations = unit.declarations;
    generated.split.push_back(!declarations.empty());
    std::ostringstream instances;
    status = write_file(request.sources.front(), generate_adapter(source.kernel_file, *source.definition,
                                                                  source.binding, unit, instances, grid));
    if (!status.ok())
      return fail_all(std::move(status));
    if (!declarations.empty()) {
      request.sources.push_back(input_directory / "vecops_compute.cpp");
      // The concrete program or explicit instantiation owns its full ABI.
      // Parallelism and other adapter-only bindings may vary independently
      // only for a unit that does not have access to the spec namespace.
      const auto end_of_environment = source_text.find('\n');
      const bool standalone = end_of_environment != source_text.npos &&
        std::string_view(source_text).substr(end_of_environment + 1).starts_with("// vecops-standalone-compute-v1\n");
      std::string prelude;
      if (standalone) {
        prelude = "#define VECOPS_DSL_STANDALONE_COMPUTE 1\n";
        prelude += spec_headers;
        generated.standalone.insert(fs::absolute(request.sources.back()));
      } else {
        prelude = "#include \"vecops_spec.h\"\n";
      }
      status = write_file(request.sources.back(), prelude + std::string(adapter_headers) +
                          "\n" + std::string(unit.body) + "\n" + instances.str());
      if (!status.ok())
        return fail_all(std::move(status));
    }
    request.sources.insert(request.sources.end(), source.translation_units.begin(), source.translation_units.end());
    request.generated_include_directory = input_directory;
    if (!source.translation_units.empty())
      request.generated_compile_definitions.emplace_back("VECOPS_SOURCE_HAS_TRANSLATION_UNITS=1");
    if (!source.generated_source_root.empty()) {
      // The adapter includes the generated entry by its physical path. Make
      // path macros and any debug location agree with the logical source set
      // for both the entry and all separately compiled translation units.
      if (declarations.empty())
        request.generated_compile_options.push_back(
          "-ffile-prefix-map=" + source.generated_source_root.string() + "/=/vecops/generated/");
      if (source_text.starts_with("// compiler environment: ") &&
          source_text.find("#include \"vecops/execution/KernelSupport.h\"\n") != std::string::npos &&
          source_text.find("#define VECOPS_DSL_SCRATCH_PLAN 1\n") != std::string::npos)
        request.precompiled_header = dsl_header_prefix(source_text.find(streaming_policy) != std::string_view::npos);
    }
    request.build_directory = batch.build_directory / "tasks" / std::to_string(index);
    request.artifact_directory = attempt / "artifacts" / std::to_string(index);
    batch.tasks.push_back(std::move(request));
  }

  auto built = detail::compile_tasks(batch, &generated);
  // Validate before the provider can publish under the earlier identity.
  runtime::BuildInputValidator::Stage before_publication;
  for (const auto& recipe : recipes)
    if (!recipe.source->validate_inputs.validate(before_publication))
      return fail_all(invalid("kernel build inputs changed during compilation; artifact was not published"));
  if (built.success)
    for (const auto& publish : generated.publish)
      publish();
  results.reserve(recipes.size());
  for (std::size_t index = 0; index < recipes.size(); ++index) {
    if (index >= built.tasks.size() || !built.tasks[index].success || !built.tasks[index].kernel_library) {
      std::string message = "kernel batch compilation failed";
      if (index < built.tasks.size() && !built.tasks[index].error.empty())
        message += ": " + built.tasks[index].error;
      else if (!built.error.empty())
        message += ": " + built.error;
      if (built.configure && !built.configure->output.empty())
        message += "\n[configure log: " + built.configure->log_path.string() + "]\n" +
                   built.configure->output.substr(
                     built.configure->output.size() > 6000 ? built.configure->output.size() - 6000 : 0);
      if (built.build && !built.build->output.empty())
        message +=
          "\n[build log: " + built.build->log_path.string() + "]\n" +
          built.build->output.substr(built.build->output.size() > 6000 ? built.build->output.size() - 6000 : 0);
      results.emplace_back(runtime::Status(runtime::StatusCode::ExecutionError, std::move(message)));
      continue;
    }
    auto executable = runtime::Executable::load(*built.tasks[index].kernel_library);
    if (!executable) {
      results.emplace_back(executable.status());
      continue;
    }
    const auto& source = *recipes[index].source;
    if (executable.value()->operator_name() != source.definition->name() ||
        executable.value()->specialization_key() != source.binding.specialization_key) {
      results.emplace_back(
        runtime::Status(runtime::StatusCode::AbiMismatch, "generated kernel identity does not match its binding"));
      continue;
    }
    results.emplace_back(std::move(executable).value());
  }
  return results;
}

} // namespace vecops::compiler
