// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file Provider.cpp
 * @brief Side-effect-controlled artifact cache provider implementation.
 *
 * Persistent publication builds in a unique staging directory then renames it
 * into its key path. CacheOnly uses the same lookup format but never creates a
 * directory, staging entry, or lock and never invokes the build callback.
 */

#include "vecops/runtime/Provider.h"

#include <atomic>
#include <cerrno>
#include <exception>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <system_error>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace vecops::runtime {
namespace {

namespace fs = std::filesystem;
std::atomic<std::uint64_t> temporary_counter{0};
std::atomic_uint artifact_readers{0};

Status status(StatusCode code, std::string message) {
  return Status(code, std::move(message));
}

std::uint64_t hash_text(std::uint64_t hash, std::string_view text) {
  for (const unsigned char byte : text) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

std::string hash_key(std::string_view first, std::string_view second) {
  auto hash = hash_text(UINT64_C(14695981039346656037), first);
  hash = hash_text(hash, ":");
  hash = hash_text(hash, std::to_string(first.size()));
  hash = hash_text(hash, ":");
  hash = hash_text(hash, second);
  std::ostringstream output;
  output << std::hex << std::setw(16) << std::setfill('0') << hash;
  return output.str();
}

bool library_file(const fs::path& path) {
  const auto extension = path.extension().string();
  return extension == ".so" || extension == ".dylib" || extension == ".dll";
}

std::string input_identity(const ArtifactProviderConfig& config, const BoundKernelRecipe& recipe) {
  const auto identity =
    recipe.artifact_key.empty() ? recipe.recipe_id + ";" + recipe.specialization_key : recipe.artifact_key;
  return "kernel-abi:" + std::to_string(VECOPS_KERNEL_ABI_VERSION_MAJOR) + ";" +
         std::to_string(config.namespace_key.size()) + ":" + config.namespace_key + identity;
}

} // namespace

void begin_artifact_read_only() {
  artifact_readers.fetch_add(1);
}

void end_artifact_read_only() {
  auto readers = artifact_readers.load();
  do {
    if (readers == 0)
      throw std::logic_error("artifact read-only scope is not active");
  } while (!artifact_readers.compare_exchange_weak(readers, readers - 1));
}

bool artifact_read_only() {
  return artifact_readers.load() != 0;
}

Status missing_prepared_artifact(const BoundKernelRecipe& recipe, std::string_view detail) {
  auto name = recipe.source && recipe.source->definition ? recipe.source->definition->name() : recipe.recipe_id;
  std::ostringstream message;
  message << "cache-only kernel artifact missing for " << name << " (" << detail << ')';
  if (recipe.source) {
    message << " tensors";
    for (const auto& value : recipe.source->binding.arguments.values()) {
      if (const auto* tensor = std::get_if<TensorView>(&value)) {
        message << " dtype=" << static_cast<unsigned>(tensor->dtype) << " shape=[";
        for (std::size_t index = 0; index < tensor->sizes.size(); ++index)
          message << (index ? "," : "") << tensor->sizes[index];
        message << ']';
      }
    }
  }
  const auto source_marker = recipe.recipe_id + ";source=";
  if (recipe.artifact_key.starts_with(source_marker)) {
    const auto source = std::string_view(recipe.artifact_key).substr(source_marker.size());
    message << " source=" << source.substr(0, source.find(';'));
  }
  message << " specialization=" << recipe.specialization_key << " recipe=" << recipe.recipe_id;
  return status(StatusCode::NotFound, std::move(message).str());
}

ArtifactWriteLease::~ArtifactWriteLease() {
  ::close(descriptor_);
}

Result<std::unique_ptr<ArtifactWriteLease>> ArtifactWriteLease::acquire(const fs::path& path) {
  std::error_code error;
  fs::create_directories(path.parent_path(), error);
  if (error)
    return status(StatusCode::InternalError, "cannot create cache namespace for writer lease: " + error.message());
  const auto descriptor = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
  if (descriptor == -1)
    return status(StatusCode::InternalError, "cannot open artifact writer lease: " +
      std::error_code(errno, std::generic_category()).message());
  auto lease = std::unique_ptr<ArtifactWriteLease>(new ArtifactWriteLease(descriptor));
  while (::flock(descriptor, LOCK_EX) != 0) {
    if (errno != EINTR)
      return status(StatusCode::InternalError, "cannot acquire artifact writer lease: " +
        std::error_code(errno, std::generic_category()).message());
  }
  return lease;
}

ArtifactExecutableProvider::ArtifactExecutableProvider(ArtifactProviderConfig config)
  : config_(std::move(config)) {
}

fs::path ArtifactExecutableProvider::write_lease_path(const BoundKernelRecipe& recipe) const {
  if (config_.mode != ArtifactCacheMode::ReadWrite || config_.cache_directory.empty())
    return {};
  return fs::weakly_canonical(config_.cache_directory) / hash_key("namespace", config_.namespace_key) /
    (key(recipe) + ".lock");
}

std::string ArtifactExecutableProvider::key(const BoundKernelRecipe& recipe) const {
  return hash_key(config_.namespace_key, input_identity(config_, recipe));
}

Result<std::shared_ptr<Executable>> ArtifactExecutableProvider::load_cached(const BoundKernelRecipe& recipe,
                                                                            std::string_view cache_key) const {
  if (!config_.installed_libraries.empty()) {
    const auto found = config_.installed_libraries.find(recipe.specialization_key);
    if (found == config_.installed_libraries.end())
      return status(StatusCode::NotFound, "specialization is absent from the installation manifest");
    auto executable = Executable::load(found->second);
    if (!executable)
      return executable.status();
    if (executable.value()->specialization_key() != recipe.specialization_key)
      return status(StatusCode::AbiMismatch, "installed artifact specialization key mismatch");
    return executable;
  }
  if (config_.cache_directory.empty())
    return status(StatusCode::NotFound, "artifact cache directory is not configured");
  const auto directory =
    config_.cache_directory / hash_key("namespace", config_.namespace_key) / std::string(cache_key);
  std::error_code error;
  if (!fs::is_directory(directory, error) || error)
    return status(StatusCode::NotFound, "kernel artifact is not cached");
  std::ifstream manifest(directory / "vecops-cache-identity.txt", std::ios::binary);
  const std::string identity{std::istreambuf_iterator<char>(manifest), std::istreambuf_iterator<char>()};
  if (!manifest || identity != input_identity(config_, recipe))
    return status(StatusCode::NotFound, "artifact input manifest is absent or mismatched");
  fs::path library;
  for (fs::directory_iterator iterator(directory, error), end; !error && iterator != end; iterator.increment(error)) {
    if (iterator->is_regular_file(error) && library_file(iterator->path())) {
      if (!library.empty())
        return status(StatusCode::LoadError, "cache entry contains multiple kernel libraries");
      library = iterator->path();
    }
  }
  if (error)
    return status(StatusCode::LoadError, "cannot inspect kernel cache entry: " + error.message());
  if (library.empty())
    return status(StatusCode::NotFound, "kernel cache entry has no library");
  auto executable = Executable::load(library);
  if (!executable)
    return executable.status();
  if (executable.value()->specialization_key() != recipe.specialization_key)
    return status(StatusCode::AbiMismatch, "cached artifact specialization key mismatch");
  return std::move(executable).value();
}

Result<std::shared_ptr<Executable>> ArtifactExecutableProvider::publish(const BoundKernelRecipe& recipe,
                                                                        std::string_view cache_key,
                                                                        std::shared_ptr<Executable> executable) const {
  if (config_.cache_directory.empty())
    return status(StatusCode::InvalidArgument, "ReadWrite mode requires a cache directory");
  const auto namespace_directory = config_.cache_directory / hash_key("namespace", config_.namespace_key);
  const auto destination = namespace_directory / std::string(cache_key);
  std::error_code error;
  fs::create_directories(namespace_directory, error);
  if (error)
    return status(StatusCode::InternalError, "cannot create cache namespace: " + error.message());
  const auto identity = input_identity(config_, recipe);
  const auto matching_manifest = [&] {
    std::ifstream manifest(destination / "vecops-cache-identity.txt", std::ios::binary);
    const std::string text{std::istreambuf_iterator<char>(manifest), std::istreambuf_iterator<char>()};
    return manifest && text == identity;
  };
  if (fs::exists(destination, error)) {
    auto cached = load_cached(recipe, cache_key);
    if (cached || cached.status().code() != StatusCode::NotFound || !matching_manifest())
      return cached;
  }

  fs::path temporary;
  try {
    std::random_device nonce;
    for (unsigned attempt = 0; attempt < 128; ++attempt) {
      std::ostringstream suffix;
      suffix << std::hex << nonce() << '-' << nonce() << '-'
             << temporary_counter.fetch_add(1, std::memory_order_relaxed);
      auto candidate = namespace_directory / (std::string(cache_key) + ".tmp-" + suffix.str());
      // Only an atomic successful create grants ownership. Another process,
      // DSO or an abandoned staging entry may already own this candidate.
      if (fs::create_directory(candidate, error)) {
        temporary = std::move(candidate);
        break;
      }
      if (error && error != std::errc::file_exists)
        return status(StatusCode::InternalError, "cannot create cache staging directory: " + error.message());
    }
  } catch (const std::exception& exception) {
    return status(StatusCode::InternalError, "cannot name cache staging directory: " + std::string(exception.what()));
  }
  if (temporary.empty())
    return status(StatusCode::InternalError, "cache staging directory collision retry limit exceeded");
  {
    std::ofstream manifest(temporary / "vecops-cache-identity.txt", std::ios::binary);
    manifest << identity;
    if (!manifest) {
      fs::remove_all(temporary);
      return status(StatusCode::InternalError, "cannot write artifact input manifest");
    }
  }
  const auto extension = executable->module()->path().extension();
  const auto staged_library = temporary / ("kernel" + extension.string());
  fs::copy_file(executable->module()->path(), staged_library, fs::copy_options::none, error);
  if (error) {
    fs::remove_all(temporary);
    return status(StatusCode::InternalError, "cannot stage compiled kernel: " + error.message());
  }
  fs::rename(temporary, destination, error);
  if (error) {
    // Repair a removed library in an otherwise valid cache entry. A hard
    // link publishes the complete file without overwriting a racing writer.
    if (matching_manifest()) {
      fs::create_hard_link(staged_library, destination / staged_library.filename(), error);
      fs::remove_all(temporary);
      if (error && error != std::errc::file_exists)
        return status(StatusCode::InternalError, "cannot restore missing kernel library: " + error.message());
      return load_cached(recipe, cache_key);
    }
    fs::remove_all(temporary);
    if (fs::exists(destination))
      return load_cached(recipe, cache_key);
    return status(StatusCode::InternalError, "cannot publish compiled kernel: " + error.message());
  }
  return load_cached(recipe, cache_key);
}

Result<std::shared_ptr<Executable>> ArtifactExecutableProvider::lookup(const BoundKernelRecipe& recipe) {
  const auto cache_key = key(recipe);
  {
    std::lock_guard lock(mutex_);
    if (const auto found = memory_cache_.find(cache_key); found != memory_cache_.end())
      return found->second;
  }
  if (config_.mode == ArtifactCacheMode::CompileOnly)
    return status(StatusCode::NotFound, "kernel artifact is not memoized in compile-only mode");
  auto cached = load_cached(recipe, cache_key);
  if (!cached)
    return cached.status();
  {
    std::lock_guard lock(mutex_);
    memory_cache_.insert_or_assign(cache_key, cached.value());
  }
  return std::move(cached).value();
}

Result<std::shared_ptr<Executable>> ArtifactExecutableProvider::adopt(const BoundKernelRecipe& recipe,
                                                                      std::shared_ptr<Executable> executable) {
  if (executable == nullptr)
    return status(StatusCode::InternalError, "batch compiler returned null");
  if (recipe.source != nullptr && recipe.source->definition != nullptr &&
      executable->operator_name() != recipe.source->definition->name())
    return status(StatusCode::AbiMismatch, "batch artifact operator name mismatch");
  if (executable->specialization_key() != recipe.specialization_key)
    return status(StatusCode::AbiMismatch, "batch artifact specialization key mismatch");
  if (config_.mode == ArtifactCacheMode::CacheOnly)
    return status(StatusCode::NotFound, "cache-only provider cannot adopt a compiled artifact");
  const auto cache_key = key(recipe);
  if (config_.mode == ArtifactCacheMode::ReadWrite) {
    auto cached = publish(recipe, cache_key, std::move(executable));
    if (!cached)
      return cached.status();
    executable = std::move(cached).value();
  }
  {
    std::lock_guard lock(mutex_);
    memory_cache_.insert_or_assign(cache_key, executable);
  }
  return executable;
}

Result<std::shared_ptr<Executable>> ArtifactExecutableProvider::resolve(const BoundKernelRecipe& recipe) {
  const auto cache_key = key(recipe);
  std::shared_ptr<InFlight> in_flight;
  {
    std::unique_lock lock(mutex_);
    if (const auto found = memory_cache_.find(cache_key); found != memory_cache_.end())
      return found->second;
    if (const auto found = in_flight_.find(cache_key); found != in_flight_.end()) {
      in_flight = found->second;
      in_flight->ready.wait(lock, [&] { return in_flight->complete; });
      return *in_flight->result;
    }
    in_flight = std::make_shared<InFlight>();
    in_flight_.emplace(cache_key, in_flight);
  }

  auto resolved = [&]() -> Result<std::shared_ptr<Executable>> {
    try {
      const auto blocked = [&] {
        return missing_prepared_artifact(recipe, "native binary " + cache_key + " in " + config_.namespace_key);
      };
      if (config_.mode != ArtifactCacheMode::CompileOnly) {
        auto cached = load_cached(recipe, cache_key);
        if (cached)
          return cached;
        if (cached.status().code() != StatusCode::NotFound)
          return cached.status();
      }
      if (config_.mode == ArtifactCacheMode::CacheOnly || artifact_read_only())
        return blocked();
      if (!config_.build)
        return status(StatusCode::NotFound, "kernel compilation is not configured");

      std::unique_ptr<ArtifactWriteLease> writer;
      if (const auto path = write_lease_path(recipe); !path.empty()) {
        auto acquired = ArtifactWriteLease::acquire(path);
        if (!acquired)
          return acquired.status();
        writer = std::move(acquired).value();
        // Another process may have published while this rank waited.
        auto cached = load_cached(recipe, cache_key);
        if (cached || cached.status().code() != StatusCode::NotFound)
          return cached;
      }
      if (artifact_read_only())
        return blocked();

      auto compiled = config_.build(recipe);
      if (!compiled)
        return compiled.status();
      if (compiled.value() == nullptr)
        return status(StatusCode::InternalError, "kernel builder returned null");
      if (compiled.value()->specialization_key() != recipe.specialization_key)
        return status(StatusCode::AbiMismatch, "compiled artifact specialization key mismatch");
      if (config_.mode == ArtifactCacheMode::ReadWrite) {
        auto cached = publish(recipe, cache_key, compiled.value());
        if (!cached)
          return cached.status();
        compiled = std::move(cached);
      }
      return compiled;
    } catch (const std::exception& error) {
      return status(StatusCode::InternalError, "kernel resolution threw an exception: " + std::string(error.what()));
    } catch (...) {
      return status(StatusCode::InternalError, "kernel resolution threw an unknown exception");
    }
  }();

  {
    std::lock_guard lock(mutex_);
    if (resolved)
      memory_cache_.insert_or_assign(cache_key, resolved.value());
    in_flight->result.emplace(resolved);
    in_flight->complete = true;
    in_flight_.erase(cache_key);
  }
  in_flight->ready.notify_all();
  return resolved;
}

} // namespace vecops::runtime
