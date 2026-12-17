// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file Operator.cpp
 * @brief KernelCall normalization, ordered recipe dispatch, and execution.
 *
 * The source-recipe implementation binds all metadata before a provider can
 * load or compile an artifact. In particular `match` is metadata-only and
 * build-free, whereas provider resolution is the intentionally side-effectful
 * boundary. This file does not allocate tensor storage or workspace.
 */

#include "vecops/runtime/Operator.h"

#include "vecops/execution/Parallel.h"

#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace vecops::runtime {
namespace {

OperatorSchema logical_schema(const KernelDef& definition) {
  std::vector<ParameterSchema> parameters;
  parameters.reserve(definition.parameters().size());
  for (const auto& parameter : definition.parameters()) {
    if (const auto* tensor = std::get_if<TensorDef>(&parameter)) {
      TensorConstraint constraint;
      constraint.rank = static_cast<std::uint32_t>(tensor->shape.size());
      constraint.device_type = tensor->device_type;
      constraint.device_index = tensor->device_index;
      constraint.optional = tensor->optional;
      constraint.required_flags = tensor->readable() && tensor->writable() ? VECOPS_TENSOR_READ | VECOPS_TENSOR_WRITE
                                  : tensor->writable()                     ? VECOPS_TENSOR_WRITE
                                                                           : VECOPS_TENSOR_READ;
      if (tensor->dtype.dtype())
        constraint.dtype_mask = dtype_bit(*tensor->dtype.dtype());
      constraint.sizes.reserve(tensor->shape.size());
      constraint.strides.reserve(tensor->strides.size());
      auto convert = [](const DimensionDef& dimension) {
        if (dimension.kind() == DimensionDef::Kind::Fixed)
          return DimensionConstraint::constant(dimension.fixed_value());
        if (dimension.kind() == DimensionDef::Kind::Dynamic && !dimension.alignment().is_symbol() &&
            !dimension.lower_bound().is_symbol() && !dimension.upper_bound().is_symbol())
          return DimensionConstraint::dynamic(dimension.lower_bound().fixed_value(),
                                              dimension.upper_bound().fixed_value(),
                                              dimension.alignment().fixed_value());
        return DimensionConstraint::any();
      };
      for (const auto& dimension : tensor->shape)
        constraint.sizes.push_back(convert(dimension));
      for (const auto& dimension : tensor->strides)
        constraint.strides.push_back(convert(dimension));
      parameters.push_back(ParameterSchema{tensor->name, std::move(constraint)});
    } else {
      const auto& scalar = std::get<ValueDef>(parameter);
      parameters.push_back(ParameterSchema{scalar.name, ScalarConstraint{dtype_bit(scalar.dtype)}});
    }
  }
  return OperatorSchema(definition.name(), std::move(parameters));
}

std::string fingerprint_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    return {};
  std::uint64_t hash = UINT64_C(14695981039346656037);
  char buffer[64 * 1024];
  while (input) {
    input.read(buffer, sizeof(buffer));
    for (std::streamsize index = 0; index < input.gcount(); ++index) {
      hash ^= static_cast<unsigned char>(buffer[index]);
      hash *= UINT64_C(1099511628211);
    }
  }
  std::ostringstream output;
  output << std::hex << std::setw(16) << std::setfill('0') << hash;
  return output.str();
}

nint_t effective_parallelism(const VecopsExecutionContext* context) noexcept {
  const VecopsThreadPoolV1* pool = nullptr;
  nint_t requested = 0;
  if (context != nullptr) {
    if (context->struct_size >=
        offsetof(VecopsExecutionContext, requested_threads) + sizeof(context->requested_threads))
      requested = static_cast<nint_t>(context->requested_threads);
    if (context->struct_size >= offsetof(VecopsExecutionContext, thread_pool) + sizeof(context->thread_pool))
      pool = context->thread_pool;
  }
  const auto available = execution::max_parallelism(pool);
  return requested > 0 ? std::min(requested, available) : available;
}

void specialize_parallelism_in_place(BoundKernelRecipe& bound, nint_t parallelism) {
  if (bound.source == nullptr)
    return;
  const auto resolved_parallelism = bound.source->definition && bound.source->definition->runtime_parallelism()
    ? 1 : std::max<nint_t>(1, parallelism);
  const auto old_suffix = ";$Parallelism=i:" + std::to_string(bound.source->parallelism);
  if (resolved_parallelism == bound.source->parallelism &&
      bound.source->binding.specialization_key.ends_with(old_suffix) &&
      bound.specialization_key.ends_with(old_suffix) && bound.artifact_key.ends_with(old_suffix))
    return;
  auto source = std::make_shared<BoundKernelRecipe::SourceInstantiation>(*bound.source);
  auto remove_suffix = [&](std::string& value) {
    if (value.ends_with(old_suffix))
      value.resize(value.size() - old_suffix.size());
  };
  remove_suffix(source->binding.specialization_key);
  remove_suffix(bound.specialization_key);
  remove_suffix(bound.artifact_key);
  source->parallelism = resolved_parallelism;
  const auto suffix = ";$Parallelism=i:" + std::to_string(source->parallelism);
  source->binding.specialization_key += suffix;
  bound.specialization_key += suffix;
  bound.artifact_key += suffix;
  bound.source = std::move(source);
}

} // namespace

BuildInputValidator::BuildInputValidator(Callback callback) {
  if (callback)
    callbacks_.push_back(std::make_shared<const Callback>(std::move(callback)));
}

void BuildInputValidator::append(const BuildInputValidator& other) {
  if (this == &other) {
    const auto copy = other.callbacks_;
    callbacks_.insert(callbacks_.end(), copy.begin(), copy.end());
  } else {
    callbacks_.insert(callbacks_.end(), other.callbacks_.begin(), other.callbacks_.end());
  }
}

bool BuildInputValidator::operator()() const {
  Stage stage;
  return validate(stage);
}

bool BuildInputValidator::validate(Stage& stage) const {
  bool valid = true;
  for (const auto& callback : callbacks_) {
    const auto found = stage.results_.find(callback);
    bool current;
    if (found != stage.results_.end()) {
      current = found->second;
    } else {
      current = (*callback)();
      stage.results_.emplace(callback, current);
    }
    if (!current)
      valid = false;
  }
  return valid;
}

BoundKernelRecipe specialize_parallelism(BoundKernelRecipe recipe, nint_t parallelism) {
  specialize_parallelism_in_place(recipe, parallelism);
  return recipe;
}

SourceKernelRecipe::SourceKernelRecipe(std::string id, std::filesystem::path kernel_file,
                                       std::shared_ptr<const KernelDef> definition, std::string source_fingerprint,
                                       SpecializationValues default_values, std::function<bool()> validate_inputs)
  : SourceKernelRecipe(std::move(id), std::move(kernel_file), std::move(definition), std::move(source_fingerprint),
                       std::move(default_values), std::move(validate_inputs), {}) {
}

SourceKernelRecipe::SourceKernelRecipe(std::string id, std::filesystem::path kernel_file,
                                       std::shared_ptr<const KernelDef> definition, std::string source_fingerprint,
                                       SpecializationValues default_values, std::function<bool()> validate_inputs,
                                       std::vector<std::filesystem::path> translation_units,
                                       std::filesystem::path generated_source_root)
  : id_(std::move(id))
  , kernel_file_(std::move(kernel_file))
  , definition_(std::move(definition))
  , source_fingerprint_(source_fingerprint.empty() ? fingerprint_file(kernel_file_) : source_fingerprint)
  , default_values_(std::move(default_values))
  , validate_inputs_(std::move(validate_inputs))
  , translation_units_(std::move(translation_units))
  , generated_source_root_(std::move(generated_source_root)) {
  for (auto& unit : translation_units_)
    unit = std::filesystem::weakly_canonical(kernel_file_.parent_path() / unit);
  if (source_fingerprint.empty() && !translation_units_.empty()) {
    auto fingerprints = [](const auto& units) {
      std::string result;
      for (const auto& unit : units)
        result += ";" + fingerprint_file(unit);
      return result;
    };
    auto snapshot = fingerprints(translation_units_);
    source_fingerprint_ += ";translation-units" + snapshot;
    validate_inputs_.append([units = translation_units_, snapshot = std::move(snapshot), fingerprints] {
      return fingerprints(units) == snapshot;
    });
  }
}

Result<BoundKernelRecipe> KernelRecipe::bind_if_applicable(const KernelCall& call) const {
  if (auto status = match(call); !status.ok())
    return status;
  return bind(call);
}

Result<BoundKernel> SourceKernelRecipe::bind_arguments(const KernelCall& call) const {
  if (definition_ == nullptr)
    return Status(StatusCode::InternalError, "source kernel recipe is incomplete");
  auto values = default_values_;
  for (const auto& [name, value] : call.values())
    values.insert_or_assign(name, value);
  return bind_kernel_call(*definition_, KernelCall(call.arguments(), std::move(values)));
}

Result<BoundKernel> SourceKernelRecipe::match_arguments(const KernelCall& call) const {
  if (definition_ == nullptr || id_.empty() || kernel_file_.empty())
    return Status(StatusCode::InternalError, "source kernel recipe is incomplete");
  auto binding = bind_arguments(call);
  if (!binding)
    return Status(StatusCode::NotApplicable, binding.status().message());
  return binding;
}

Status SourceKernelRecipe::match(const KernelCall& call) const {
  auto binding = match_arguments(call);
  return binding ? Status::success() : binding.status();
}

Result<BoundKernelRecipe> SourceKernelRecipe::bind(const KernelCall& call) const {
  auto binding = bind_arguments(call);
  if (!binding)
    return binding.status();
  return make_recipe(std::move(binding).value());
}

Result<BoundKernelRecipe> SourceKernelRecipe::bind_if_applicable(const KernelCall& call) const {
  auto binding = match_arguments(call);
  if (!binding)
    return binding.status();
  return make_recipe(std::move(binding).value());
}

BoundKernelRecipe SourceKernelRecipe::make_recipe(BoundKernel binding) const {
  auto source = std::make_shared<BoundKernelRecipe::SourceInstantiation>(
    BoundKernelRecipe::SourceInstantiation{kernel_file_, definition_, std::move(binding)});
  source->validate_inputs = validate_inputs_;
  source->translation_units = translation_units_;
  source->generated_source_root = generated_source_root_;
  source->binding.specialization_key += ";$Parallelism=i:1";
  return BoundKernelRecipe{id_, source->binding.specialization_key,
                           id_ + ";source=" + source_fingerprint_ + ";" + definition_->canonical() + ";" +
                             source->binding.specialization_key,
                           std::move(source)};
}

Result<std::vector<std::size_t>>
OrderedDispatchPolicy::candidates(const KernelCall&,
                                  std::span<const std::shared_ptr<const KernelRecipe>> recipes) const {
  std::vector<std::size_t> result(recipes.size());
  std::iota(result.begin(), result.end(), std::size_t{0});
  return result;
}

Operator::Operator(OperatorSchema schema, std::vector<std::shared_ptr<const KernelRecipe>> recipes,
                   std::shared_ptr<const DispatchPolicy> dispatch_policy, std::shared_ptr<ExecutableProvider> provider)
  : schema_(std::move(schema))
  , recipes_(std::move(recipes))
  , dispatch_policy_(std::move(dispatch_policy))
  , provider_(std::move(provider)) {
}

Operator::Operator(KernelDef definition, std::vector<std::shared_ptr<const KernelRecipe>> recipes,
                   std::shared_ptr<const DispatchPolicy> dispatch_policy, std::shared_ptr<ExecutableProvider> provider)
  : schema_(logical_schema(definition))
  , kernel_definition_(std::make_shared<KernelDef>(std::move(definition)))
  , recipes_(std::move(recipes))
  , dispatch_policy_(std::move(dispatch_policy))
  , provider_(std::move(provider)) {
}

Result<KernelCall> Operator::normalize(const KernelCall& call) const {
  if (kernel_definition_ == nullptr) {
    auto status = schema_.validate(call.arguments());
    if (!status.ok())
      return status;
    return call;
  }
  auto binding = bind_kernel_call(*kernel_definition_, call);
  if (!binding)
    return binding.status();
  auto status = schema_.validate(binding.value().arguments);
  if (!status.ok())
    return status;
  return KernelCall(binding.value().arguments, binding.value().values);
}

Result<std::shared_ptr<Executable>> Operator::resolve(const ArgumentMetadata& arguments) const {
  return resolve(KernelCall(arguments), nullptr);
}

Result<std::shared_ptr<Executable>> Operator::resolve(const KernelCall& call,
                                                      const VecopsExecutionContext* context) const {
  auto normalized = normalize(call);
  if (!normalized)
    return normalized.status();
  return resolve_normalized(normalized.value(), context);
}

Result<std::shared_ptr<Executable>> Operator::resolve_artifact(const KernelCall& call, nint_t parallelism) const {
  if (parallelism <= 0)
    return Status(StatusCode::InvalidArgument, "artifact parallelism must be positive");
  auto normalized = normalize(call);
  if (!normalized)
    return normalized.status();
  return resolve_normalized(normalized.value(), nullptr, parallelism);
}

Result<std::shared_ptr<Executable>> Operator::resolve_normalized(const KernelCall& call,
                                                                 const VecopsExecutionContext* context,
                                                                 nint_t target_width) const {
  if (dispatch_policy_ == nullptr || provider_ == nullptr)
    return Status(StatusCode::InternalError, "operator has no dispatch policy or executable provider");
  auto candidates = dispatch_policy_->candidates(call, recipes_);
  if (!candidates)
    return candidates.status();
  Status last_status(StatusCode::NotFound, "no kernel recipe accepted this invocation");
  for (const auto index : candidates.value()) {
    if (index >= recipes_.size() || recipes_[index] == nullptr)
      return Status(StatusCode::InternalError, "dispatch policy returned an invalid recipe index");
    const auto& recipe = recipes_[index];
    auto bound = recipe->bind_if_applicable(call);
    if (!bound) {
      if (bound.status().code() == StatusCode::NotApplicable) {
        last_status = bound.status();
        continue;
      }
      return bound.status();
    }
    if (bound.value().recipe_id.empty())
      bound.value().recipe_id = std::string(recipe->id());
    const bool dynamic_workers = bound.value().source && bound.value().source->definition &&
                                 bound.value().source->definition->runtime_parallelism();
    if (!dynamic_workers && !target_width)
      target_width = effective_parallelism(context);
    bound.value() = specialize_parallelism(std::move(bound).value(), dynamic_workers ? 1 : target_width);
    auto executable = provider_->resolve(bound.value());
    if (executable) {
      if (executable.value() == nullptr)
        return Status(StatusCode::InternalError, "executable provider returned a null executable");
      if (executable.value()->operator_name() != schema_.name())
        return Status(StatusCode::AbiMismatch, "resolved executable belongs to a different operator");
      if (executable.value()->specialization_key() != bound.value().specialization_key)
        return Status(StatusCode::AbiMismatch, "resolved executable has a different specialization key");
      return executable;
    }
    if (executable.status().code() == StatusCode::NotFound || executable.status().code() == StatusCode::NotApplicable) {
      last_status = executable.status();
      continue;
    }
    return executable.status();
  }
  return last_status;
}

Status Operator::invoke(const ArgumentMetadata& arguments, void* workspace, std::uint64_t workspace_size,
                        const VecopsExecutionContext* context) const {
  auto normalized = normalize(KernelCall(arguments));
  if (!normalized)
    return normalized.status();
  auto executable = resolve_normalized(normalized.value(), context);
  if (!executable)
    return executable.status();
  return executable.value()->invoke(normalized.value().arguments(), workspace, workspace_size, context);
}

Status Operator::invoke(const KernelCall& call, const VecopsExecutionContext* context, void* workspace,
                        std::uint64_t workspace_size) const {
  auto normalized = normalize(call);
  if (!normalized)
    return normalized.status();
  auto executable = resolve_normalized(normalized.value(), context);
  if (!executable)
    return executable.status();
  return executable.value()->invoke(normalized.value().arguments(), workspace, workspace_size, context);
}

} // namespace vecops::runtime
