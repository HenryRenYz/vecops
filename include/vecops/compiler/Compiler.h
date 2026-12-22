// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file Compiler.h
 * @brief Isolated CMake-based compilation of vecops kernel artifact DSOs.
 *
 * `Compiler` generates one top-level project containing one or more task
 * fragments and launches CMake subprocesses without a shell. Requests describe
 * caller-owned filesystem locations; compilation creates or writes the
 * requested generated-source, build, artifact, and log paths. It does not
 * cache results or synchronize concurrent writers, so callers must provide
 * distinct directories or external locking.
 */
#pragma once

#include <functional>

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "vecops/runtime/Executable.h"
#include "vecops/runtime/KernelDefinition.h"

namespace vecops::runtime {
struct BoundKernelRecipe;
}

namespace vecops::compiler {

/** @brief How a generated kernel project consumes Vecops. */
enum class SdkLayout {
  /** @brief Detect a source tree, otherwise treat the path as a package location. */
  Auto,
  /** @brief Use `add_subdirectory()` on a vecops source checkout. */
  SourceTree,
  /** @brief Use `find_package(Vecops CONFIG)` with an installed/build-tree package. */
  Package,
};

/**
 * @brief Location and consumption mode for the vecops SDK.
 *
 * This structure owns its path value.  `Compiler::compile` only reads it, but
 * the referenced SDK files must remain accessible until all subprocesses
 * finish.
 */
struct SdkSpec {
  /** @brief Source root, install prefix, or directory containing `VecopsConfig.cmake`. */
  std::filesystem::path path;
  /** @brief Resolution mode applied to `path`. */
  SdkLayout layout = SdkLayout::Auto;
};

/**
 * @brief Native build tools and environment used by one compiler invocation.
 *
 * Explicit compiler paths override inherited `CC`/`CXX` in the generated CMake
 * configuration.  The environment map augments the current process
 * environment for child processes only; it does not mutate this process.
 */
/** Compilation-only observation. Callbacks must not throw. Runtime invocation
 * never enters this callback. Full subprocess output remains in log_path. */
struct BuildEvent {
  std::string phase;
  std::string state;
  std::filesystem::path log_path;
  double elapsed_seconds = 0;
  int exit_code = 0;
};

/** @brief Creation policy for eligible shared header prefixes.
 * Auto reuses prepared entries, Always also builds missing entries on demand,
 * and Never disables both loading and explicit preparation.
 */
enum class PchPolicy { Auto, Always, Never };

struct ToolchainSpec {
  /** @brief CMake executable to invoke. */
  std::filesystem::path cmake_program = "cmake";
  /** @brief Optional C compiler passed as `CMAKE_C_COMPILER`. */
  std::optional<std::filesystem::path> c_compiler;
  /** @brief Optional C++ compiler passed as `CMAKE_CXX_COMPILER`. */
  std::optional<std::filesystem::path> cxx_compiler;
  /** @brief Optional CMake toolchain file. */
  std::optional<std::filesystem::path> toolchain_file;
  /** @brief Optional CMake generator name. */
  std::optional<std::string> generator;
  /** @brief Shared directory for configured native build rules. */
  std::filesystem::path configuration_cache;
  std::filesystem::path installed_configuration_cache;
  /** @brief Optional content attestation of the SDK, compiler, and target. */
  std::string configuration_identity;
  /** @brief CMake build type supplied to single-config generators. */
  std::string build_type = "Release";
  /** @brief Requested parallel jobs; zero uses the build tool default. */
  std::size_t parallel_jobs = 0;

  /**
   * @brief Additional environment entries for CMake subprocesses.
   *
   * The current process environment is inherited.  Explicit compiler arguments
   * above take precedence over inherited `CC` and `CXX` values.
   */
  std::map<std::string, std::string> environment;
  /** quiet/progress/verbose; presentation does not change artifact identity. */
  std::string output_mode = "progress";
  std::function<void(const BuildEvent&)> observer;
  /** @brief Build-time optimization only. Does not change module compatibility. */
  PchPolicy pch = PchPolicy::Auto;
};

/**
 * @brief Reusable policy for compiling declarative `__kernel__` source files.
 *
 * The config is copied into `Compiler`. `work_directory` is an attempt root,
 * not a cache: each `compile_kernel` call creates a fresh child build below it. Persistent artifact lookup and publication remain a runtime-provider
 * responsibility.
 */
struct KernelCompilerConfig {
  /** @brief Vecops headers/libraries consumed by generated projects. */
  SdkSpec sdk;
  /** @brief CMake executable, compilers, and subprocess environment. */
  ToolchainSpec toolchain;
  /** Fresh per-attempt build graphs are created below this directory. */
  std::filesystem::path work_directory;
  /** @brief Optional vecops target architecture override for generated kernels. */
  std::optional<std::string> target_arch;
  /** @brief Extra include paths appended to the generated target. */
  std::vector<std::filesystem::path> include_directories;
  /** @brief Extra preprocessor definitions appended to the generated target. */
  std::vector<std::string> compile_definitions;
  /** @brief Extra compiler options appended to the generated target. */
  std::vector<std::string> compile_options;
  /** @brief Per-translation-unit flags applied after configured compile options. */
  std::vector<std::string> translation_unit_options;
  /** @brief Extra library search paths appended to the generated target. */
  std::vector<std::filesystem::path> link_directories;
  /** @brief Extra libraries appended to the generated target. */
  std::vector<std::string> link_libraries;
  /** @brief Extra linker options appended to the generated target. */
  std::vector<std::string> link_options;
};

/**
 * @brief Complete, cache-independent description of one kernel module build.
 *
 * The request is a value object.  Paths are interpreted by the local process;
 * source and include inputs are read, while the distinct build and artifact
 * directories may be created and written by `compile`.
 */
struct KernelBuildRequest {
  /** @brief CMake-safe target identifier for the generated kernel library. */
  std::string target_name;
  /** @brief Optional output library filename stem. */
  std::optional<std::string> output_name;
  /**
   * @brief Target architecture accepted by vecops kernel CMake helpers.
   *
   * Examples include Scalar, AVX, AVX2, AVX512, Native, NEON, SVE, SVE2, and
   * supported fixed-vector variants for the current host architecture.
   */
  std::optional<std::string> target_arch;
  /** @brief vecops SDK location and consumption mode. */
  SdkSpec sdk;
  /** @brief Native tools and child-process environment. */
  ToolchainSpec toolchain;
  /** @brief Link the generated module to the Vecops runtime target. */
  bool link_runtime = true;

  /** @brief Kernel source files read during generation and compilation. */
  std::vector<std::filesystem::path> sources;
  /** @brief Include directories added to the generated kernel target. */
  std::vector<std::filesystem::path> include_directories;
  /** @brief Preprocessor definitions added to the generated kernel target. */
  std::vector<std::string> compile_definitions;
  /** @brief Compiler options added to the generated kernel target. */
  std::vector<std::string> compile_options;
  /** @brief Linker search directories added to the generated kernel target. */
  std::vector<std::filesystem::path> link_directories;
  /** @brief Link libraries added to the generated kernel target. */
  std::vector<std::string> link_libraries;
  /** @brief Linker options added to the generated kernel target. */
  std::vector<std::string> link_options;

  /** @brief Batch-private include directory for generated headers. */
  std::optional<std::filesystem::path> generated_include_directory;
  /** @brief Specialization-specific definitions and options. */
  std::vector<std::string> generated_compile_definitions;
  std::vector<std::string> generated_compile_options;

  /** @brief Stable header prefix of the first translation unit, if supplied by its generator.
   *
   * ToolchainSpec::pch controls creation and reuse for GCC and Clang.
   * GCC requires a content-attested toolchain. The generator must
   * preserve the include order and macro state of the textual translation unit.
   */
  std::string precompiled_header;

  /** @brief Ninja work directory for this build. */
  std::filesystem::path build_directory;
  /** @brief Destination of the linked kernel module. */
  std::filesystem::path artifact_directory;

  /** @brief Extra `-D` entries passed as literal CMake cache values. */
  std::map<std::string, std::string> cmake_cache_variables;
};

/** @brief Progress stage reached by a compiler invocation. */
enum class BuildStage {
  /** @brief Compilation did not begin validation. */
  None,
  /** @brief Request validation is running or failed. */
  Validate,
  /** @brief Generated CMake project is being written. */
  Generate,
  /** @brief CMake configuration is running or failed. */
  Configure,
  /** @brief CMake build (and any legacy install target) is running or failed. */
  BuildAndInstall,
  /** @brief Artifact discovery completed successfully. */
  Complete,
};

/**
 * @brief Captured result of one CMake subprocess.
 *
 * `output` is copied from `log_path` after the process exits.  No process is
 * left running when this value is returned.
 */
struct CommandResult {
  /** @brief Exact argument vector supplied without shell parsing. */
  std::vector<std::string> arguments;
  /** @brief Process exit code, or a launcher-specific failure code. */
  int exit_code = -1;
  /** @brief File written with combined subprocess stdout and stderr. */
  std::filesystem::path log_path;
  /** @brief Captured log contents available after process completion. */
  std::string output;
};

/**
 * @brief Complete outcome of `Compiler::compile`.
 *
 * This is returned for all outcomes instead of throwing.  On failure, `stage`
 * identifies the furthest reached phase and `error` explains validation or
 * filesystem failure; subprocess details are populated when available.
 */
struct BuildResult {
  /** @brief True only after build and artifact discovery succeed. */
  bool success = false;
  /** @brief Furthest phase reached. */
  BuildStage stage = BuildStage::None;
  /** @brief Human-readable failure detail, empty on success. */
  std::string error;
  /** @brief Configure subprocess result when configuration was attempted. */
  std::optional<CommandResult> configure;
  /** @brief Build subprocess result; name retained for source compatibility. */
  std::optional<CommandResult> build_and_install;
  /** @brief Requested artifact directory, whether or not build succeeded. */
  std::filesystem::path artifact_directory;
  /** @brief Files discovered under `artifact_directory` after a successful install. */
  std::vector<std::filesystem::path> artifact_files;
  /** @brief Located kernel DSO when exactly one suitable artifact is found. */
  std::optional<std::filesystem::path> kernel_library;
};

/** Independently linked kernel modules scheduled in one Ninja build. */
struct KernelBuildBatchRequest {
  std::vector<KernelBuildRequest> tasks;
  std::filesystem::path build_directory;
};

/** @brief Outcome of one configure/build command plus per-task discovery. */
struct BuildBatchResult {
  /** @brief True when every task completed and exposed its requested DSO. */
  bool success = false;
  /** @brief Furthest batch-wide phase reached. */
  BuildStage stage = BuildStage::None;
  /** @brief Batch-wide validation or subprocess error. */
  std::string error;
  /** @brief Shared configure subprocess result. */
  std::optional<CommandResult> configure;
  /** @brief Shared build subprocess result. */
  std::optional<CommandResult> build;
  /** @brief Results in the same order as `KernelBuildBatchRequest::tasks`. */
  std::vector<BuildResult> tasks;
};

/**
 * @brief Reuse CMake-configured SDK rules and compile kernel modules with Ninja.
 *
 * Configuring rules is serialized per toolchain identity. Build attempts own
 * separate output directories and artifact lookup is handled by the provider.
 */
class Compiler {
public:
  Compiler() = default;
  explicit Compiler(KernelCompilerConfig config)
    : kernel_config_(std::move(config)) {
  }

  /**
   * @brief Validate, generate, configure, build, and discover one kernel DSO.
   * @param request Complete source, SDK, toolchain, and output-path description.
   * @return Detailed build result; errors are represented in the result.
   *
   * Creates the build, artifact and log files. Configures the toolchain only
   * if no matching build rules have been published.
   */
  [[nodiscard]] BuildResult compile(const KernelBuildRequest& request) const;

  /** Prepare configured rules and optionally shared DSL headers.
   * With common_headers, Auto and Always populate eligible entries for
   * the configured target. Only SME targets need the streaming prefix.
   */
  void prepare(bool common_headers = false) const;

  /** @brief Query enabled HAS_* macros of the configured kernel target.
   * Uses the same SDK, target flags and per-translation-unit options as a
   * kernel. Materializes missing build rules but never builds a PCH or DSO.
   */
  [[nodiscard]] std::vector<std::string> target_features() const;

  /**
   * @brief Build many kernel module targets through one Ninja graph.
   *
   * Tasks must share one SDK and toolchain. Target-specific architecture,
   * sources, compile/link options, and output directories remain independent.
   * Cached toolchain rules are reused across independent build graphs.
   */
  [[nodiscard]] BuildBatchResult compile_batch(const KernelBuildBatchRequest& request) const;

  /**
   * @brief Bind, generate, compile, and load a C++ file defining `__kernel__`.
   *
   * This is intentionally cache-independent. Every call creates a fresh build
   * attempt; cache lookup/publication is owned by an executable provider.
   * Generated kernels report zero external workspace because allocation is
   * wholly owned by the user kernel.
   */
  [[nodiscard]] runtime::Result<std::shared_ptr<runtime::Executable>>
  compile_kernel(const std::filesystem::path& kernel_file, const runtime::KernelDef& definition,
                 const runtime::KernelCall& call) const;

  /** @brief Compile the source instantiation carried by a bound recipe. */
  [[nodiscard]] runtime::Result<std::shared_ptr<runtime::Executable>>
  compile_kernel(const runtime::BoundKernelRecipe& recipe) const;

  /**
   * @brief Compile source-backed bound recipes through one generated project.
   * @return One result per input recipe, preserving input order.
   */
  [[nodiscard]] std::vector<runtime::Result<std::shared_ptr<runtime::Executable>>>
  compile_kernels(std::span<const runtime::BoundKernelRecipe> recipes, std::size_t parallel_jobs = 0) const;

  /**
   * @brief Return the optional source-kernel policy retained by this compiler.
   *
   * An empty value means `compile(request)` remains available but
   * `compile_kernel(...)` cannot construct its generated build request.
   */
  [[nodiscard]] const std::optional<KernelCompilerConfig>& kernel_config() const {
    return kernel_config_;
  }

  /**
   * @brief Canonical grouping key for one native build domain.
   *
   * Compiler instances with equal non-empty keys can contribute source
   * recipes to the same batch even when they are distinct C++ objects.
   */
  [[nodiscard]] std::string batch_key() const;

private:
  static std::string dsl_header_prefix(bool streaming);
  [[nodiscard]] KernelBuildRequest kernel_build_request() const;
  std::optional<KernelCompilerConfig> kernel_config_;
};

} // namespace vecops::compiler
