// SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
// SPDX-License-Identifier: MIT
/**
 * @file Compiler.cpp
 * @brief Cache the SDK's configured toolchain rules and build batches with Ninja.
 */

#include "GeneratedUnits.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <spawn.h>
#include <sstream>
#include <system_error>
#include <tuple>
#include <utility>

#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace vecops::compiler {
namespace {

namespace fs = std::filesystem;

std::string read_file(const fs::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return {};
  }
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

std::string cmake_quote(std::string value) {
  std::string quoted = "\"";
  for (const char character : value) {
    switch (character) {
    case '\\':
      quoted += "\\\\";
      break;
    case '"':
      quoted += "\\\"";
      break;
    case '$':
      quoted += "\\$";
      break;
    case ';':
      quoted += "\\;";
      break;
    case '\n':
      quoted += "\\n";
      break;
    case '\r':
      quoted += "\\r";
      break;
    default:
      quoted += character;
      break;
    }
  }
  quoted += '"';
  return quoted;
}

void append_path_list(std::ostringstream& cmake, const char* keyword, const std::vector<fs::path>& paths) {
  if (paths.empty()) {
    return;
  }
  cmake << "    " << keyword << '\n';
  for (const auto& path : paths) {
    cmake << "        " << cmake_quote(fs::absolute(path).lexically_normal().string()) << '\n';
  }
}

void append_string_list(std::ostringstream& cmake, const char* keyword, const std::vector<std::string>& values) {
  if (values.empty()) {
    return;
  }
  cmake << "    " << keyword << '\n';
  for (const auto& value : values) {
    cmake << "        " << cmake_quote(value) << '\n';
  }
}

bool is_source_tree(const fs::path& path) {
  return fs::is_regular_file(path / "CMakeLists.txt") && fs::is_directory(path / "include" / "vecops") &&
         fs::is_regular_file(path / "cmake" / "VecopsKernelTargets.cmake");
}

std::optional<fs::path> package_config_directory(const fs::path& path) {
  if (fs::is_regular_file(path / "VecopsConfig.cmake")) {
    return path;
  }
  const auto lib_config = path / "lib" / "cmake" / "Vecops";
  if (fs::is_regular_file(lib_config / "VecopsConfig.cmake")) {
    return lib_config;
  }
  const auto lib64_config = path / "lib64" / "cmake" / "Vecops";
  if (fs::is_regular_file(lib64_config / "VecopsConfig.cmake")) {
    return lib64_config;
  }
  return std::nullopt;
}

std::optional<std::string> validate(const KernelBuildRequest& request) {
  static const std::regex target_pattern{"^[A-Za-z_][A-Za-z0-9_.+-]*$"};
  if (!std::regex_match(request.target_name, target_pattern)) {
    return "target_name must be a non-empty CMake-safe identifier";
  }
  if (request.output_name && !std::regex_match(*request.output_name, target_pattern)) {
    return "output_name must be a CMake-safe filename stem";
  }
  if (request.toolchain.cmake_program.empty()) {
    return "toolchain.cmake_program is required";
  }
  if (request.sources.empty()) {
    return "at least one kernel source is required";
  }
  for (const auto& source : request.sources) {
    if (!fs::is_regular_file(source)) {
      return "kernel source does not exist: " + source.string();
    }
  }

  for (const auto& directory : request.include_directories) {
    if (!fs::is_directory(directory)) {
      return "include directory does not exist: " + directory.string();
    }
  }
  for (const auto& directory : request.link_directories) {
    if (!fs::is_directory(directory)) {
      return "link directory does not exist: " + directory.string();
    }
  }
  for (const auto& [name, value] : request.toolchain.environment) {
    (void)value;
    if (name.empty() || name.find('=') != std::string::npos) {
      return "toolchain environment contains an invalid variable name";
    }
  }
  if (request.sdk.path.empty()) {
    return "sdk.path is required";
  }
  if (request.build_directory.empty() || request.artifact_directory.empty())
    return "build and artifact directories are required";
  if (fs::weakly_canonical(request.build_directory) == fs::weakly_canonical(request.artifact_directory))
    return "build and artifact directories must be distinct";
  if (fs::exists(request.artifact_directory) && !fs::is_empty(request.artifact_directory))
    return "artifact directory must be absent or empty";
  if (request.generated_include_directory && !fs::is_directory(*request.generated_include_directory))
    return "generated include directory does not exist";
  return std::nullopt;
}

std::string generated_task(const KernelBuildRequest& request) {
  std::ostringstream cmake;
  cmake << "vecops_add_kernel_library(\n"
           "    NO_INSTALL\n";
  if (!request.link_runtime)
    cmake << "    NO_RUNTIME\n";
  cmake << "    NAME " << cmake_quote(request.target_name) << '\n';
  if (request.output_name) {
    cmake << "    OUTPUT_NAME " << cmake_quote(*request.output_name) << '\n';
  }
  if (request.target_arch) {
    cmake << "    TARGET_ARCH " << cmake_quote(*request.target_arch) << '\n';
  }
  append_path_list(cmake, "SOURCES", request.sources);
  append_path_list(cmake, "INCLUDE_DIRECTORIES", request.include_directories);
  append_string_list(cmake, "COMPILE_DEFINITIONS", request.compile_definitions);
  append_string_list(cmake, "COMPILE_OPTIONS", request.compile_options);
  append_path_list(cmake, "LINK_DIRECTORIES", request.link_directories);
  append_string_list(cmake, "LINK_LIBRARIES", request.link_libraries);
  append_string_list(cmake, "LINK_OPTIONS", request.link_options);
  cmake << ")\n"
           "set_target_properties("
        << request.target_name << " PROPERTIES\n"
        << "    LIBRARY_OUTPUT_DIRECTORY " << cmake_quote(fs::absolute(request.artifact_directory).string()) << '\n'
        << "    RUNTIME_OUTPUT_DIRECTORY " << cmake_quote(fs::absolute(request.artifact_directory).string()) << '\n'
        << ")\n";
  return cmake.str();
}

std::string os_error(const std::string& prefix, int error) {
  return prefix + ": " + std::error_code(error, std::generic_category()).message();
}

void write_all(int fd, const char* data, std::size_t size) {
  while (size != 0) {
    const auto written = ::write(fd, data, size);
    if (written > 0) {
      data += written;
      size -= static_cast<std::size_t>(written);
      continue;
    }
    if (written < 0 && errno == EINTR)
      continue;
    return;
  }
}

std::string unique_search_path(std::string_view path) {
  std::set<std::string_view> seen;
  std::string result;
  while (true) {
    const auto separator = path.find(':');
    const auto entry = path.substr(0, separator);
    if (seen.insert(entry).second) {
      if (seen.size() > 1)
        result += ':';
      result += entry;
    }
    if (separator == path.npos)
      return result;
    path.remove_prefix(separator + 1);
  }
}

std::map<std::string, std::string> effective_environment(const ToolchainSpec& toolchain) {
  std::map<std::string, std::string> merged_environment;
  for (char** entry = environ; entry != nullptr && *entry != nullptr; ++entry) {
    const std::string value(*entry);
    const auto separator = value.find('=');
    if (separator != std::string::npos) {
      merged_environment[value.substr(0, separator)] = value.substr(separator + 1);
    }
  }
  for (const auto& [name, value] : toolchain.environment) {
    merged_environment[name] = value;
  }

  // Use the same search path for configuration identity and child processes.
  // Keep the order and the first empty (working directory) component.
  if (auto path = merged_environment.find("PATH"); path != merged_environment.end())
    path->second = unique_search_path(path->second);
  return merged_environment;
}

CommandResult run_command(const std::vector<std::string>& arguments, const fs::path& log_path,
                          const ToolchainSpec& toolchain, std::string phase) {
  CommandResult result;
  result.arguments = arguments;
  result.log_path = log_path;
  const auto started = std::chrono::steady_clock::now();
  const auto notify = [&](const char* state) {
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    if (toolchain.observer) {
      try {
        toolchain.observer(BuildEvent{phase, state, log_path, elapsed, result.exit_code});
      } catch (...) { /* An observer cannot invalidate a completed native build. */
      }
    }
    if (toolchain.output_mode != "quiet" || (std::string_view(state) == "finished" && result.exit_code != 0)) {
      ::flockfile(stderr);
      if (std::string_view(state) == "started")
        std::fprintf(stderr, "[vecops] %s...\n", phase.c_str());
      else
        std::fprintf(stderr, "[vecops] %s %s (%.2fs)%s%s\n", phase.c_str(), result.exit_code == 0 ? "done" : "failed",
                     elapsed, result.exit_code == 0 ? "" : "; log: ", result.exit_code == 0 ? "" : log_path.c_str());
      ::funlockfile(stderr);
    }
  };
  if (toolchain.output_mode != "quiet" && toolchain.output_mode != "progress" && toolchain.output_mode != "verbose")
    throw std::invalid_argument("build output_mode must be quiet, progress or verbose");
  notify("started");
  struct Completion {
    const decltype(notify)& callback;
    ~Completion() {
      callback("finished");
    }
  } completion{notify};

  const int log_fd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
  if (log_fd < 0) {
    result.output = os_error("cannot open subprocess log", errno);
    return result;
  }

  int output_pipe[2] = {-1, -1};
  if (::pipe(output_pipe) != 0) {
    result.output = os_error("cannot create subprocess output pipe", errno);
    ::close(log_fd);
    return result;
  }

  posix_spawn_file_actions_t actions;
  int spawn_error = ::posix_spawn_file_actions_init(&actions);
  const bool actions_initialized = spawn_error == 0;
  if (spawn_error == 0) {
    spawn_error = ::posix_spawn_file_actions_adddup2(&actions, output_pipe[1], STDOUT_FILENO);
  }
  if (spawn_error == 0) {
    spawn_error = ::posix_spawn_file_actions_adddup2(&actions, output_pipe[1], STDERR_FILENO);
  }
  if (spawn_error == 0) {
    spawn_error = ::posix_spawn_file_actions_addclose(&actions, output_pipe[0]);
  }
  if (spawn_error == 0) {
    spawn_error = ::posix_spawn_file_actions_addclose(&actions, output_pipe[1]);
  }
  if (spawn_error == 0) {
    spawn_error = ::posix_spawn_file_actions_addclose(&actions, log_fd);
  }
  if (spawn_error != 0) {
    if (actions_initialized) {
      ::posix_spawn_file_actions_destroy(&actions);
    }
    ::close(output_pipe[0]);
    ::close(output_pipe[1]);
    ::close(log_fd);
    result.output = os_error("cannot prepare subprocess", spawn_error);
    return result;
  }

  const auto merged_environment = effective_environment(toolchain);

  // An OpenMP-bound caller may have narrowed its master thread to one CPU.
  // CMake and Ninja inherit the calling thread's mask, which would otherwise
  // serialize a nominally parallel cold build.  The launcher can provide the
  // complete rank-local build mask explicitly; taskset applies it only to the
  // subprocess tree, leaving model-thread placement unchanged.
  std::vector<std::string> spawn_arguments;
  if (const auto found = merged_environment.find("VECOPS_BUILD_CPU_LIST");
      found != merged_environment.end() && !found->second.empty()) {
    spawn_arguments = {"taskset", "--cpu-list", found->second};
    spawn_arguments.insert(spawn_arguments.end(), arguments.begin(), arguments.end());
  } else {
    spawn_arguments = arguments;
  }
  result.arguments = spawn_arguments;

  std::vector<char*> argv;
  argv.reserve(spawn_arguments.size() + 1);
  for (auto& argument : spawn_arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);

  std::vector<std::string> environment_storage;
  environment_storage.reserve(merged_environment.size());
  for (const auto& [name, value] : merged_environment) {
    environment_storage.push_back(name + "=" + value);
  }
  std::vector<char*> envp;
  envp.reserve(environment_storage.size() + 1);
  for (auto& entry : environment_storage) {
    envp.push_back(entry.data());
  }
  envp.push_back(nullptr);

  pid_t child = -1;
  spawn_error = ::posix_spawnp(&child, spawn_arguments.front().c_str(), &actions, nullptr, argv.data(), envp.data());
  ::posix_spawn_file_actions_destroy(&actions);
  ::close(output_pipe[1]);
  if (spawn_error != 0) {
    ::close(output_pipe[0]);
    ::close(log_fd);
    result.output = os_error("failed to launch command", spawn_error);
    result.exit_code = spawn_error == ENOENT ? 127 : 126;
    return result;
  }

  // CMake/Ninja already reports real target progress (for example [17/63]).
  // Preserve that stream in the stage log and expose it immediately to the
  // caller instead of making a cold precompile appear hung until waitpid.
  char buffer[64 * 1024];
  while (true) {
    const auto count = ::read(output_pipe[0], buffer, sizeof(buffer));
    if (count > 0) {
      write_all(log_fd, buffer, static_cast<std::size_t>(count));
      if (toolchain.output_mode == "verbose") {
        ::flockfile(stderr);
        write_all(STDERR_FILENO, buffer, static_cast<std::size_t>(count));
        ::funlockfile(stderr);
      }
      continue;
    }
    if (count < 0 && errno == EINTR)
      continue;
    break;
  }
  ::close(output_pipe[0]);
  ::close(log_fd);

  int status = 0;
  while (::waitpid(child, &status, 0) < 0) {
    if (errno != EINTR) {
      result.output = os_error("waitpid failed", errno);
      return result;
    }
  }
  if (WIFEXITED(status)) {
    result.exit_code = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    result.exit_code = 128 + WTERMSIG(status);
  }
  result.output = read_file(log_path);
  if (result.output.empty() && result.exit_code == 127) {
    result.output = "executable not found: " + arguments.front();
  } else if (result.output.empty() && result.exit_code == 126) {
    result.output = "failed to launch command: " + arguments.front();
  }
  return result;
}

void append_cache_argument(std::vector<std::string>& command, const std::string& name, const std::string& value) {
  command.push_back("-D" + name + "=" + value);
}

std::vector<fs::path> collect_artifacts(const fs::path& directory) {
  std::vector<fs::path> result;
  std::error_code error;
  for (fs::recursive_directory_iterator iterator(directory, error), end; !error && iterator != end;
       iterator.increment(error)) {
    if (iterator->is_regular_file(error)) {
      result.push_back(iterator->path());
    }
  }
  return result;
}

std::optional<fs::path> find_kernel_library(const std::vector<fs::path>& files, const KernelBuildRequest& request) {
  const std::string output_name = request.output_name.value_or(request.target_name);
  for (const auto& file : files) {
    const auto extension = file.extension().string();
    const auto filename = file.filename().string();
    if ((extension == ".so" || extension == ".dylib" || extension == ".dll") &&
        filename.find(output_name) != std::string::npos) {
      return file;
    }
  }
  return std::nullopt;
}

const fs::path policy_path = "/vecops/toolchain";
constexpr std::string_view rule_target = "vecops_kernel_rule";
constexpr std::string_view rule_source = "vecops_kernel_rule.cpp";
constexpr std::string_view rule_includes = "vecops_generated_includes";
constexpr std::string_view rule_definitions = "-DVECOPS_GENERATED_DEFINITIONS";
constexpr std::string_view rule_options = "-DVECOPS_GENERATED_OPTIONS";

struct ResolvedSdk {
  SdkLayout layout;
  fs::path path;
};

ResolvedSdk resolve_sdk(const SdkSpec& sdk) {
  const auto path = fs::canonical(sdk.path);
  auto layout = sdk.layout;
  if (layout == SdkLayout::Auto)
    layout = is_source_tree(path) ? SdkLayout::SourceTree : SdkLayout::Package;
  if (layout == SdkLayout::SourceTree && is_source_tree(path))
    return {layout, path};
  if (layout == SdkLayout::Package)
    if (const auto config = package_config_directory(path))
      return {layout, *config};
  throw std::invalid_argument("invalid Vecops SDK: " + path.string());
}

std::string generated_project(const KernelBuildRequest& request, const ResolvedSdk& sdk, const fs::path& path) {
  auto prototype = request;
  prototype.target_name = rule_target;
  prototype.output_name = rule_target;
  prototype.sources = {path / rule_source};
  prototype.include_directories.push_back(path / rule_includes);
  prototype.compile_definitions.emplace_back(rule_definitions.substr(2));
  prototype.compile_options.emplace_back(rule_options);
  prototype.artifact_directory = path / "module";

  std::ostringstream cmake;
  cmake << "cmake_minimum_required(VERSION 3.22)\n"
           "project(VecopsKernelRules LANGUAGES C CXX)\n";
  if (sdk.layout == SdkLayout::SourceTree) {
    cmake << "set(VECOPS_BUILD_TESTING OFF CACHE BOOL \"\" FORCE)\n"
             "set(VECOPS_BUILD_BENCHMARKS OFF CACHE BOOL \"\" FORCE)\n"
             "set(VECOPS_BUILD_COMPILER OFF CACHE BOOL \"\" FORCE)\n"
             "add_subdirectory(" << cmake_quote(sdk.path.string()) << " vecops-sdk EXCLUDE_FROM_ALL)\n"
             "include(" << cmake_quote((sdk.path / "cmake/VecopsKernelTargets.cmake").string()) << ")\n";
  } else {
    cmake << "find_package(Vecops CONFIG REQUIRED)\n";
  }
  cmake << "file(WRITE " << cmake_quote((path / "CXX.id").string())
        << " \"${CMAKE_CXX_COMPILER_ID}\")\n";
  cmake << generated_task(prototype);
  for (const auto& phase : {"COMPILER", "LINKER"}) {
    cmake << "set_property(TARGET " << rule_target << " PROPERTY CXX_" << phase
          << "_LAUNCHER /bin/sh " << cmake_quote((path / "record.sh").string()) << ' '
          << cmake_quote((path / (std::string(phase) + ".argv")).string()) << ")\n";
  }
  return cmake.str();
}

void write_file(const fs::path& path, std::string_view content) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(content.data(), static_cast<std::streamsize>(content.size()));
  stream.close();
  if (!stream)
    throw std::runtime_error("cannot write " + path.string());
}

std::vector<std::string> read_argv(const fs::path& path) {
  std::ifstream stream(path, std::ios::binary);
  std::vector<std::string> arguments;
  for (std::string argument; std::getline(stream, argument, '\0');)
    arguments.push_back(std::move(argument));
  if (arguments.empty())
    throw std::runtime_error("no toolchain command recorded in " + path.string());
  return arguments;
}

std::size_t output_argument(const std::vector<std::string>& arguments) {
  const auto output = std::find(arguments.begin(), arguments.end(), "-o");
  if (output == arguments.end() || std::next(output) == arguments.end())
    throw std::runtime_error("expected a compiler or linker command with an explicit output");
  return static_cast<std::size_t>(std::next(output) - arguments.begin());
}

bool is_launcher(std::string_view name) {
  return name.starts_with("CMAKE_") && name.ends_with("_LAUNCHER");
}

bool configuration_environment(std::string_view name) {
  static const std::set<std::string_view> names{
    "PATH", "CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", "CPATH", "CPLUS_INCLUDE_PATH",
    "C_INCLUDE_PATH", "LIBRARY_PATH", "LD_LIBRARY_PATH", "SDKROOT", "CONDA_BUILD_SYSROOT", "OpenMP_ROOT", "GCC_EXEC_PREFIX",
    "COMPILER_PATH", "MACOSX_DEPLOYMENT_TARGET", "PKG_CONFIG", "PKG_CONFIG_PATH", "PKG_CONFIG_LIBDIR",
    "PKG_CONFIG_SYSROOT_DIR"};
  return !is_launcher(name) && (name.starts_with("CMAKE_") || names.contains(name));
}

bool presentation_environment(std::string_view name) {
  return is_launcher(name) || name == "CMAKE_BUILD_PARALLEL_LEVEL" || name == "CMAKE_MESSAGE_LOG_LEVEL" ||
    name == "CMAKE_COLOR_DIAGNOSTICS" || name == "VECOPS_BUILD_CPU_LIST" || name == "VECOPS_CACHE_DIR";
}

std::optional<fs::path> configuration_toolchain(const KernelBuildRequest& request,
                                                const std::map<std::string, std::string>& environment) {
  if (const auto option = request.cmake_cache_variables.find("CMAKE_TOOLCHAIN_FILE");
      option != request.cmake_cache_variables.end())
    return option->second.empty() ? std::nullopt : std::optional(fs::absolute(option->second));
  if (request.toolchain.toolchain_file)
    return fs::absolute(*request.toolchain.toolchain_file);
  if (const auto option = environment.find("CMAKE_TOOLCHAIN_FILE");
      option != environment.end() && !option->second.empty())
    return fs::absolute(option->second);
  return std::nullopt;
}

std::string rule_identity(const KernelBuildRequest& request, const ResolvedSdk& sdk, std::string_view project) {
  std::ostringstream identity;
  auto add = [&](std::string_view value) { identity << value.size() << ':' << value; };
  auto file = [&](const fs::path& path) {
    add(path.string());
    if (fs::is_regular_file(path)) {
      add(std::to_string(fs::file_size(path)));
      add(std::to_string(fs::last_write_time(path).time_since_epoch().count()));
    }
  };
  add("vecops-kernel-rules-v3");
  add(project);
  const auto& toolchain = request.toolchain;
  file(toolchain.cmake_program);
  for (const auto& tool : {toolchain.c_compiler, toolchain.cxx_compiler})
    if (tool)
      file(*tool);
  const auto environment = effective_environment(toolchain);
  if (const auto path = configuration_toolchain(request, environment)) {
    if (!fs::is_regular_file(*path))
      throw std::invalid_argument("CMake toolchain file does not exist: " + path->string());
    add(path->string());
    add(read_file(*path));
  }
  add(toolchain.configuration_identity);
  add(toolchain.generator.value_or("Ninja"));
  add(toolchain.build_type);
  for (const auto& [name, value] : request.cmake_cache_variables) {
    if (name != "CMAKE_TOOLCHAIN_FILE") {
      add(name);
      add(value);
    }
  }
  for (const auto& [name, value] : environment)
    if (name != "CMAKE_TOOLCHAIN_FILE" && !presentation_environment(name) &&
        (configuration_environment(name) || toolchain.environment.contains(name))) {
      add(name);
      add(value);
    }

  // Package CMake exports can change independently of the runtime archive.
  // Source-tree users also depend on the files compiled into that archive.
  std::vector<fs::path> inputs;
  if (sdk.layout == SdkLayout::Package) {
    for (const auto& entry : fs::directory_iterator(sdk.path))
      if (entry.is_regular_file() && entry.path().extension() == ".cmake")
        inputs.push_back(entry.path());
  } else if (toolchain.configuration_identity.empty()) {
    for (const auto* directory : {"cmake", "src", "include", "third_party"}) {
      if (!fs::is_directory(sdk.path / directory))
        continue;
      for (const auto& entry : fs::recursive_directory_iterator(sdk.path / directory))
        if (entry.is_regular_file())
          inputs.push_back(entry.path());
    }
    inputs.push_back(sdk.path / "CMakeLists.txt");
  }
  std::sort(inputs.begin(), inputs.end());
  for (const auto& input : inputs)
    file(input);
  return identity.str();
}

fs::path configuration_root(const ToolchainSpec& toolchain) {
  if (!toolchain.configuration_cache.empty())
    return fs::absolute(toolchain.configuration_cache);
  const auto environment = effective_environment(toolchain);
  for (const auto* variable : {"VECOPS_CACHE_DIR", "XDG_CACHE_HOME", "HOME"}) {
    if (const auto found = environment.find(variable); found != environment.end() && !found->second.empty()) {
      fs::path root = fs::absolute(found->second);
      if (std::string_view(variable) == "HOME")
        root /= ".cache";
      if (std::string_view(variable) != "VECOPS_CACHE_DIR")
        root /= "vecops";
      return root / "kernel-toolchains-v1";
    }
  }
  throw std::invalid_argument("a kernel toolchain configuration cache directory is required");
}

class ConfigurationLock {
public:
  explicit ConfigurationLock(const fs::path& path) {
    descriptor_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (descriptor_ < 0)
      throw std::runtime_error(os_error("cannot open toolchain lock", errno));
    while (::flock(descriptor_, LOCK_EX) != 0) {
      if (errno == EINTR)
        continue;
      const auto error = errno;
      ::close(descriptor_);
      throw std::runtime_error(os_error("cannot lock toolchain cache", error));
    }
  }
  ~ConfigurationLock() { ::close(descriptor_); }
  ConfigurationLock(const ConfigurationLock&) = delete;
  ConfigurationLock& operator=(const ConfigurationLock&) = delete;

private:
  int descriptor_;
};

struct ConfiguredRules {
  fs::path project;
  std::vector<std::string> compile;
  std::vector<std::string> link;
  std::string compiler_id;
  std::string object;
  std::string library;
  bool installed = false;
};

ConfiguredRules load_rules(const fs::path& project) {
  ConfiguredRules rules{project, read_argv(project / "COMPILER.argv"), read_argv(project / "LINKER.argv"),
                        read_file(project / "CXX.id"), {}, {}};
  rules.object = rules.compile[output_argument(rules.compile)];
  rules.library = rules.link[output_argument(rules.link)];
  if (std::find(rules.link.begin(), rules.link.end(), rules.object) == rules.link.end() ||
      std::none_of(rules.compile.begin(), rules.compile.end(),
                   [](const auto& value) { return fs::path(value).filename() == rule_source; }) ||
      fs::path(rules.library).filename().string().find(rule_target) == std::string::npos)
    throw std::runtime_error("configured toolchain did not expose the kernel compile/link inputs");
  return rules;
}

std::string cache_key(std::string_view identity) {
  std::uint64_t hash = UINT64_C(14695981039346656037);
  for (const unsigned char byte : identity)
    hash = (hash ^ byte) * UINT64_C(1099511628211);
  return std::to_string(hash);
}

// The recorded link line also consumes archives built inside the rule
// project. Keep an exact reference for these private outputs. An installed
// SDK is attested separately by the caller and has no project-local copies.
bool source_archives(const ConfiguredRules& rules, bool publish) {
  for (const auto& arg : rules.link) {
    const fs::path path(arg);
    if (path.extension() != ".a")
      continue;
    const auto archive = (rules.project / "build" / path).lexically_normal();
    if (!archive.string().starts_with((rules.project / "build/vecops-sdk/").string()))
      continue;
    const auto reference = rules.project / (archive.filename().string() + ".recorded");
    if (!fs::is_regular_file(archive) || !fs::file_size(archive))
      return false;
    if (publish)
      fs::copy_file(archive, reference, fs::copy_options::overwrite_existing);
    else if (!fs::is_regular_file(reference) || fs::file_size(archive) != fs::file_size(reference) ||
             read_file(archive) != read_file(reference))
      return false;
  }
  return true;
}

ConfiguredRules prepare_rules(const KernelBuildRequest& request, const ResolvedSdk& sdk, std::string_view identity,
                              std::optional<CommandResult>& configuration) {
  const auto& toolchain = request.toolchain;
  const auto root = configuration_root(toolchain);
  const auto key = cache_key(identity);
  const auto project = root / key;
  auto load = [&](const fs::path& project) -> std::optional<ConfiguredRules> {
    const auto ready = project / "ready";
    if (!fs::is_regular_file(ready))
      return std::nullopt;
    if (read_file(ready) != identity)
      throw std::runtime_error("toolchain configuration cache key collision: " + project.string());
    try {
      auto rules = load_rules(project);
      if (!source_archives(rules, false))
        return std::nullopt;
      return rules;
    } catch (const std::runtime_error&) {
      return std::nullopt;
    }
  };
  if (!toolchain.installed_configuration_cache.empty())
    if (auto installed = load(toolchain.installed_configuration_cache / key)) {
      installed->installed = true;
      return std::move(*installed);
    }
  if (auto cached = load(project))
    return std::move(*cached);

  fs::create_directories(root);
  const ConfigurationLock lock(root / (key + ".lock"));
  if (auto cached = load(project))
    return std::move(*cached);

  // CMake writes absolute paths into its build tree. Configure at the final
  // location under a lock and publish only after both commands are recorded.
  fs::remove_all(project);
  fs::create_directories(project / rule_includes);
  write_file(project / rule_source, "");
  write_file(project / "record.sh", R"sh(
set -eu
record=$1
shift
printf '%s\000' "$@" > "$record"
while [ "$#" -gt 1 ]; do
  if [ "$1" = '-o' ]; then
    : > "$2"
    exit 0
  fi
  shift
done
exit 1
)sh");
  write_file(project / "CMakeLists.txt", generated_project(request, sdk, project));

  const auto build = project / "build";
  std::vector<std::string> configure{toolchain.cmake_program.string(), "-S", project.string(), "-B",
                                    build.string(), "-G", toolchain.generator.value_or("Ninja")};
  append_cache_argument(configure, "CMAKE_BUILD_TYPE", toolchain.build_type);
  if (toolchain.c_compiler)
    append_cache_argument(configure, "CMAKE_C_COMPILER", toolchain.c_compiler->string());
  if (toolchain.cxx_compiler)
    append_cache_argument(configure, "CMAKE_CXX_COMPILER", toolchain.cxx_compiler->string());
  if (const auto path = configuration_toolchain(request, effective_environment(toolchain)))
    append_cache_argument(configure, "CMAKE_TOOLCHAIN_FILE", path->string());
  if (sdk.layout == SdkLayout::Package)
    append_cache_argument(configure, "Vecops_DIR", sdk.path.string());
  for (const auto& [name, value] : request.cmake_cache_variables)
    if (name != "CMAKE_TOOLCHAIN_FILE" || value.empty())
      append_cache_argument(configure, name, value);
  configuration = run_command(configure, project / "configure.log", toolchain, "kernels: configure");
  if (configuration->exit_code != 0)
    throw std::runtime_error("CMake toolchain configuration failed: " + configuration->log_path.string());

  // The target launchers record argv and create empty outputs. Normal SDK
  // dependencies, if consumed from source, are built by their own rules once.
  std::vector<std::string> record{toolchain.cmake_program.string(), "--build", build.string(), "--target",
                                 std::string(rule_target), "--config", toolchain.build_type};
  if (toolchain.parallel_jobs != 0)
    record.insert(record.end(), {"--parallel", std::to_string(toolchain.parallel_jobs)});
  const auto recorded = run_command(record, project / "record.log", toolchain, "kernels: record configured rules");
  if (recorded.exit_code != 0)
    throw std::runtime_error("recording configured toolchain commands failed: " + recorded.log_path.string());

  auto rules = load_rules(project);
  if (!source_archives(rules, true))
    throw std::runtime_error("configured SDK archive missing during rule publication");
  const auto ready = project / "ready";
  write_file(project / "ready.tmp", identity);
  fs::rename(project / "ready.tmp", ready);
  return rules;
}

std::string shell_quote(std::string_view arg) {
  std::string quoted = "'";
  for (const auto ch : arg)
    quoted += ch == '\'' ? "'\\''" : std::string(1, ch);
  return quoted + "'";
}

std::string ninja_escape(std::string_view value, bool path = false) {
  if (value.find_first_of("\r\n") != std::string_view::npos || (path && value.find('|') != std::string_view::npos))
    throw std::invalid_argument("invalid newline or separator in a Ninja input");
  std::string escaped;
  for (const auto ch : value) {
    if (ch == '$' || (path && (ch == ' ' || ch == ':')))
      escaped += '$';
    escaped += ch;
  }
  return escaped;
}

std::string ninja_path(const fs::path& path) { return ninja_escape(path.string(), true); }

std::string invocation(const ConfiguredRules& rules, const std::map<std::string, std::string>& environment,
                       bool link, const std::vector<std::string>& args) {
  std::string command = "cd " + shell_quote((rules.project / "build").string()) + " &&";
  auto append = [&](std::string_view token) { command += ' ' + shell_quote(token); };
  // Launchers belong to the current process (also for shared cached rules).
  const auto found = environment.find(link ? "CMAKE_CXX_LINKER_LAUNCHER" : "CMAKE_CXX_COMPILER_LAUNCHER");
  if (found != environment.end() && !found->second.empty()) {
    std::istringstream list(found->second);
    for (std::string part; std::getline(list, part, ';');)
      append(part);
  }
  for (const auto& arg : args)
    append(arg);
  return command;
}

std::vector<std::string> frontend_options(const KernelBuildRequest& task, const ConfiguredRules& rules) {
  std::vector<std::string> args;
  for (std::size_t i = 0; i < rules.compile.size(); ++i) {
    const auto& arg = rules.compile[i];
    if (arg == "-o" || arg == "-MF" || arg == "-MT" || arg == "-MQ") {
      ++i;
    } else if (arg == rule_definitions) {
      for (const auto& definition : task.generated_compile_definitions)
        args.push_back("-D" + definition);
    } else if (arg == rule_options) {
      for (const auto& flag : task.generated_compile_options)
        if (!flag.starts_with("-ffile-prefix-map=") || !flag.ends_with("=/vecops/generated/"))
          args.push_back(flag);
    } else if (arg != "-c" && arg != "-MD" && arg != "-MMD" && arg != "-MP" &&
               arg != "-D" + std::string(rule_target) + "_EXPORTS" &&
               fs::path(arg).filename() != rule_source &&
               !(arg.starts_with("-I") && fs::path(arg.substr(2)).filename() == rule_includes)) {
      args.push_back(arg);
    }
  }
  return args;
}

constexpr const char* pch_content_validation = "-fpch-validate-input-files-content";

// Eligibility is independent of when a prefix may be created. In particular,
// Always cannot override missing evidence for a custom header search.
bool supports_pch(const KernelBuildRequest& task, const ConfiguredRules& rules) {
  if (task.toolchain.pch == PchPolicy::Never)
    return false;
  if (rules.compiler_id == "Clang" || rules.compiler_id == "AppleClang")
    return true;
  // GCC does not revalidate header contents on load. Require byte-attested
  // inputs and decline additional, untracked search paths or plugins.
  if (rules.compiler_id != "GNU" || task.toolchain.configuration_identity.empty() ||
      task.toolchain.toolchain_file || !task.include_directories.empty() || !task.compile_options.empty() ||
      !task.generated_compile_definitions.empty() || !task.cmake_cache_variables.empty())
    return false;
  const auto env = effective_environment(task.toolchain);
  for (const auto* name : {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CXXFLAGS", "CPPFLAGS",
                           "CMAKE_TOOLCHAIN_FILE", "GCC_EXEC_PREFIX", "COMPILER_PATH"})
    if (const auto it = env.find(name); it != env.end() && !it->second.empty())
      return false;
  return true;
}

// Use the actual configured driver and target flags. Never cache macro
// output here: the caller owns the dependency attestation and publication.
std::set<std::string> target_macros(const KernelBuildRequest& request, const ConfiguredRules& rules,
                                    bool include_features) {
  const auto directory = configuration_root(request.toolchain) / "target-query" / rules.project.filename();
  fs::create_directories(directory);
  const ConfigurationLock lock(directory / "lock");
  const auto probe = directory / (include_features ? "features.cpp" : "streaming.cpp");
  write_file(probe, include_features ? R"cpp(#include <vecops/platform/Features.h>
#if defined(HAS_FIXED_SVE_BITS) && (!defined(HAS_FIXED_STREAMING_SVE_BITS) || FIXED_SVE_BITS != FIXED_STREAMING_SVE_BITS)
#undef HAS_SME_FA64
#endif
)cpp" : "\n");
  auto args = frontend_options(request, rules);
  args.insert(args.end(), {"-E", "-dM", "-x", "c++", probe.string()});
  const auto result = run_command(args, directory / (include_features ? "features.log" : "streaming.log"),
                                  request.toolchain, include_features ? "kernels: probe target features"
                                                                      : "kernels: probe streaming PCH");
  if (result.exit_code != 0)
    throw std::runtime_error("cannot query kernel target: " + result.log_path.string());
  std::istringstream lines(result.output);
  std::set<std::string> macros;
  for (std::string line; std::getline(lines, line);)
    if (line.starts_with("#define ")) {
      const auto end = line.find_first_of(" (\t", 8);
      macros.insert(line.substr(8, end - 8));
    }
  if (!macros.contains("__cplusplus"))
    throw std::runtime_error("missing C++ preprocessor output: " + result.log_path.string());
  return macros;
}

fs::path prepare_pch(const KernelBuildRequest& task, const ConfiguredRules& rules,
                     std::map<fs::path, std::string>& ready) {
  if (task.precompiled_header.empty() || !supports_pch(task, rules))
    return {};

  const bool gcc = rules.compiler_id == "GNU";
  auto args = frontend_options(task, rules);
  if (!gcc)
    args.emplace_back(pch_content_validation);
  std::string identity = std::to_string(task.precompiled_header.size()) + ':' + task.precompiled_header;
  for (const auto& arg : args)
    identity += std::to_string(arg.size()) + ':' + arg;
  const auto key = cache_key(identity);
  const auto packaged = rules.project / "pch-v1" / key;
  const auto filename = gcc ? "prefix.h.gch" : "prefix.pch";
  if (const auto header = packaged / filename;
      rules.installed && fs::is_regular_file(header) &&
      fs::is_regular_file(packaged / "inputs") && read_file(packaged / "inputs") == identity &&
      fs::is_regular_file(packaged / "prefix.h") && read_file(packaged / "prefix.h") == task.precompiled_header) {
    if (gcc)
      return header;
    if (ready.contains(packaged))
      return header;
    // Ask the actual compiler to validate the AST and all its input files.
    // A standalone prepare() has no per-batch work directory. Keep its
    // diagnostic under the writable cache and serialize writes to the same log.
    const auto log_directory = task.build_directory.empty()
      ? configuration_root(task.toolchain) / "pch-validation" / rules.project.filename()
      : task.build_directory;
    fs::create_directories(log_directory);
    const auto log = log_directory / ("installed-pch-" + key + ".log");
    std::optional<ConfigurationLock> log_lock;
    if (task.build_directory.empty())
      log_lock.emplace(log.string() + ".lock");
    auto check = args;
    check.insert(check.end(), {"-x", "c++", "-fsyntax-only", "-include-pch", header.string(), "/dev/null"});
    if (run_command(check, log, task.toolchain, "kernels: validate installed PCH").exit_code == 0) {
      ready.emplace(packaged, identity);
      return header;
    }
  }
  const auto path = rules.installed
    ? configuration_root(task.toolchain) / "pch-v1" / rules.project.filename() / key
    : packaged;
  const auto output = path / filename;
  if (task.toolchain.pch == PchPolicy::Auto && !fs::is_regular_file(output))
    return {};
  if (const auto found = ready.find(path); found != ready.end()) {
    if (found->second != identity)
      throw std::runtime_error("precompiled header cache key collision: " + path.string());
    return output;
  }

  fs::create_directories(path);
  const ConfigurationLock lock(path / "lock");
  const auto header = path / "prefix.h";
  const auto graph_path = path / "build.ninja";
  const auto marker = path / "inputs";
  if (!fs::is_regular_file(marker)) {
    write_file(header, task.precompiled_header);
    const auto depfile = path / "prefix.d";
    args.insert(args.end(), {"-x", "c++-header", "-MD", "-MF", depfile.string(), "-MQ", output.string(),
                             "-o", output.string() + ".pending", header.string()});
    // The compiler writes a temporary file. Only a complete PCH is visible
    // to other Ninja graphs after the locked dependency check.
    std::ostringstream graph;
    graph << "rule pch\n  command = $action\n  deps = gcc\n  depfile = " << ninja_path(depfile)
          << "\n  description = Preparing shared kernel headers\nbuild " << ninja_path(output)
          << ": pch " << ninja_path(header)
          << "\n  action = " << ninja_escape(invocation(rules, {}, false, args) + " && mv -f " +
            shell_quote(output.string() + ".pending") + ' ' + shell_quote(output.string()))
          << '\n';
    write_file(graph_path, graph.str());
    write_file(marker, identity);
  } else if (read_file(marker) != identity || read_file(header) != task.precompiled_header) {
    throw std::runtime_error("precompiled header cache key collision: " + path.string());
  }
  // Ninja stats the actual transitive include dependencies, including
  // headers outside the SDK supplied through the configured toolchain.
  const auto result = run_command({"ninja", "-C", path.string()}, path / "build.log", task.toolchain,
                                  "kernels: prepare shared PCH");
  if (result.exit_code != 0)
    throw std::runtime_error("shared kernel PCH preparation failed: " + result.log_path.string());
  ready.emplace(path, std::move(identity));
  return output;
}

// A generated object is meaningful only with a complete compiler receipt.
// In particular a depfile cannot prove the absence of new shadowing headers.
bool cacheable_units(const KernelBuildRequest& task, const ConfiguredRules& rules,
                     const std::map<std::string, std::string>& environment) {
  if ((rules.compiler_id != "GNU" && rules.compiler_id != "Clang") ||
      task.toolchain.configuration_identity.empty() || task.toolchain.toolchain_file ||
      !task.include_directories.empty() || !task.cmake_cache_variables.empty() ||
      !task.compile_options.empty() || !task.generated_compile_definitions.empty())
    return false;
  for (const auto* name : {"CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CXXFLAGS", "CPPFLAGS",
                           "CMAKE_TOOLCHAIN_FILE", "GCC_EXEC_PREFIX", "COMPILER_PATH"})
    if (auto it = environment.find(name); it != environment.end() && !it->second.empty())
      return false;
  for (const auto& flag : task.generated_compile_options)
    if (flag != "-ffp-contract=off")
      return false;
  return true;
}

// The directory hash is an accelerator only. Compare the complete length-
// framed identity and verify the object bytes before materializing a hit.
// The build graph always links attempt-private copies, never mutable cache paths.
bool restore_unit(const KernelBuildRequest& task, const ConfiguredRules& rules, const fs::path& pch,
                  const fs::path& source, const fs::path& object, detail::GeneratedUnits& generated) {
  std::string key = generated.standalone.contains(source)
    ? "vecops-standalone-object-v1;" : "vecops-generated-object-v1;";
  auto append = [&](std::string_view value) {
    key += std::to_string(value.size()) + ':';
    key.append(value);
  };
  append(task.toolchain.configuration_identity);
  append(rules.compiler_id);
  append(rules.project.string());
  append(pch.string());
  append(task.precompiled_header);
  append(source.filename().string());
  append(read_file(source));
  if (!generated.standalone.contains(source))
    append(read_file(*task.generated_include_directory / "vecops_spec.h"));
  for (const auto& arg : frontend_options(task, rules))
    append(arg);
  const auto directory = configuration_root(task.toolchain) / "objects-v1" / cache_key(key);
  const auto path = directory / "record";
  const auto record = read_file(path);
  if (record.starts_with(key)) {
    const auto end = record.find('\n', key.size());
    if (end != std::string::npos && end + 1 < record.size()) {
      const auto bytes = std::string_view(record).substr(end + 1);
      if (record.substr(key.size(), end - key.size()) == cache_key(bytes)) {
        write_file(object, bytes);
        return true;
      }
    }
  }
  generated.publish.emplace_back([directory, path, key = std::move(key), object] {
    // The source compiler calls this only after successful link and fresh
    // build-input validation. Readers only see complete immutable records.
    try {
      auto bytes = read_file(object);
      if (bytes.empty())
        return;
      fs::create_directories(directory);
      ConfigurationLock lock(directory / "lock");
      const auto temporary = directory / "pending";
      write_file(temporary, key + cache_key(bytes) + '\n' + bytes);
      fs::rename(temporary, path);
    } catch (const std::runtime_error&) {
      // Optional acceleration. Never replace a valid module with a cache error.
    }
  });
  return false;
}

void add_target(std::ostream& graph, const KernelBuildRequest& task, const ConfiguredRules& rules,
                const std::map<std::string, std::string>& environment, const fs::path& pch,
                detail::GeneratedUnits* generated) {
  const bool reusable = generated && cacheable_units(task, rules, environment);
  std::vector<std::string> objects;
  fs::create_directories(task.build_directory);
  fs::create_directories(task.artifact_directory);
  const auto outputs = fs::absolute(task.build_directory);
  const auto stem = task.output_name.value_or(task.target_name);
  auto filename = fs::path(rules.library).filename().string();
  filename.replace(filename.find(rule_target), rule_target.size(), stem);
  const auto library = fs::absolute(task.artifact_directory) / filename;
  for (const auto& file : task.sources) {
    const auto source = fs::absolute(file);
    const auto object = (outputs / (std::to_string(objects.size()) + ".o")).string();
    if (reusable && restore_unit(task, rules, pch, source, object, *generated)) {
      graph << "# Restored " << ninja_escape(source.filename().string()) << '\n';
      objects.push_back(object);
      continue;
    }
    std::vector<std::string> arguments;
    for (const auto& arg : rules.compile) {
      if (arg == rules.object)
        arguments.push_back(object);
      else if (arg == rules.object + ".d")
        arguments.push_back(object + ".d");
      else if (fs::path(arg).filename() == rule_source)
        arguments.push_back(source.string());
      else if (arg == "-D" + std::string(rule_target) + "_EXPORTS")
        arguments.push_back(generated ? "-Dvecops_generated_EXPORTS" : "-D" + task.target_name + "_EXPORTS");
      else if (arg.starts_with("-I") && fs::path(arg.substr(2)).filename() == rule_includes) {
        if (task.generated_include_directory)
          arguments.push_back("-I" + fs::absolute(*task.generated_include_directory).string());
      } else if (arg == rule_definitions) {
        for (const auto& definition : task.generated_compile_definitions)
          arguments.push_back("-D" + definition);
      } else if (arg == rule_options)
        arguments.insert(arguments.end(), task.generated_compile_options.begin(), task.generated_compile_options.end());
      else
        arguments.push_back(arg);
    }
    graph << "build " << ninja_escape(object, true) << ": compile " << ninja_path(source);
    if (generated)
      arguments.push_back("-ffile-prefix-map=" + source.parent_path().string() + "/=/vecops/units/");
    if ((generated || objects.empty()) && !pch.empty()) {
      if (rules.compiler_id == "GNU")
        arguments.insert(arguments.end(), {"-include", (pch.parent_path() / "prefix.h").string(),
                                            "-Werror=invalid-pch"});
      else
        arguments.insert(arguments.end(), {pch_content_validation, "-include-pch", pch.string()});
      graph << " | " << ninja_path(pch);
    }
    graph << "\n  action = " << ninja_escape(invocation(rules, environment, false, arguments))
          << "\n  description = Compiling " << ninja_escape(source.filename().string()) << '\n';
    objects.push_back(object);
  }

  const auto pending = fs::path(library.string() + ".pending");
  std::vector<std::string> arguments;
  for (const auto& arg : rules.link) {
    if (arg == rules.object)
      arguments.insert(arguments.end(), objects.begin(), objects.end());
    else if (arg == rules.library)
      arguments.push_back(pending.string());
    // CMake can pass the depfile through either -Wl, or a separate
    // -Xlinker argument. The configured SDK is shared and may be read-only.
    else if (arg.starts_with("-Wl,--dependency-file=") || arg.starts_with("--dependency-file="))
      arguments.push_back(arg.substr(0, arg.find('=') + 1) + (outputs / "link.d").string());
    else
      arguments.push_back(arg);
  }
  graph << "build " << ninja_path(library) << ": link";
  for (const auto& object : objects)
    graph << ' ' << ninja_escape(object, true);
  const auto link = invocation(rules, environment, true, arguments);
  const auto publish = " && mv -f " + shell_quote(pending.string()) + ' ' + shell_quote(library.string());
  graph << "\n  action = " << ninja_escape(link + publish)
        << "\n  description = Linking " << ninja_escape(filename) << '\n';
}

} // namespace

BuildResult Compiler::compile(const KernelBuildRequest& request) const {
  KernelBuildBatchRequest batch;
  batch.tasks.push_back(request);
  batch.build_directory = request.build_directory;
  auto result = compile_batch(batch);
  if (!result.tasks.empty())
    return std::move(result.tasks.front());
  BuildResult failed;
  failed.stage = result.stage;
  failed.error = std::move(result.error);
  failed.configure = std::move(result.configure);
  failed.build_and_install = std::move(result.build);
  failed.artifact_directory = request.artifact_directory;
  return failed;
}

BuildBatchResult Compiler::compile_batch(const KernelBuildBatchRequest& request) const {
  return detail::compile_tasks(request, nullptr);
}

BuildBatchResult detail::compile_tasks(const KernelBuildBatchRequest& request, GeneratedUnits* generated) {
  BuildBatchResult result;
  result.stage = BuildStage::Validate;
  result.tasks.resize(request.tasks.size());
  for (std::size_t index = 0; index < request.tasks.size(); ++index)
    result.tasks[index].artifact_directory = request.tasks[index].artifact_directory;

  try {
    if (request.tasks.empty()) {
      result.error = "a build batch requires at least one task";
      return result;
    }
    if (request.build_directory.empty()) {
      result.error = "batch build directory is required";
      return result;
    }
    if (fs::exists(request.build_directory) && !fs::is_empty(request.build_directory)) {
      result.error = "batch build directory must be absent or empty";
      return result;
    }
    std::set<std::string> target_names;
    const auto& first = request.tasks.front();
    const auto& common = first.toolchain;
    fs::create_directories(request.build_directory);
    const auto environment = effective_environment(common);
    std::ostringstream graph;
    graph << "rule compile\n  command = $action\nrule link\n  command = $action\n";
    std::map<std::string, ConfiguredRules> rules;
    std::map<fs::path, std::string> headers;
    const auto sdk = resolve_sdk(first.sdk);
    for (std::size_t index = 0; index < request.tasks.size(); ++index) {
      auto task = request.tasks[index];
      task.build_directory = request.build_directory / "tasks" / std::to_string(index);
      if (const auto error = validate(task)) {
        result.tasks[index].error = *error;
        result.error = "invalid build task " + std::to_string(index) + ": " + *error;
        return result;
      }
      if (!target_names.insert(task.target_name).second) {
        result.error = "batch target names must be unique";
        return result;
      }
      const auto toolchain_key = [](const ToolchainSpec& toolchain) {
        return std::tie(toolchain.cmake_program, toolchain.c_compiler, toolchain.cxx_compiler,
                        toolchain.toolchain_file, toolchain.generator, toolchain.build_type,
                        toolchain.configuration_cache, toolchain.installed_configuration_cache,
                        toolchain.configuration_identity,
                        toolchain.parallel_jobs, toolchain.environment);
      };
      if (task.sdk.path != first.sdk.path || task.sdk.layout != first.sdk.layout ||
          toolchain_key(task.toolchain) != toolchain_key(common) ||
          task.cmake_cache_variables != first.cmake_cache_variables) {
        result.error = "batch tasks must share the same SDK, toolchain, environment, and CMake cache options";
        return result;
      }
      const auto policy = generated_project(task, sdk, policy_path);
      auto found = rules.find(policy);
      if (found == rules.end()) {
        result.stage = BuildStage::Configure;
        const auto identity = rule_identity(task, sdk, policy);
        found = rules.emplace(policy, prepare_rules(task, sdk, identity, result.configure)).first;
      }
      result.stage = BuildStage::Generate;
      const auto pch = prepare_pch(task, found->second, headers);
      add_target(graph, task, found->second, environment, pch,
                 generated && generated->split[index] ? generated : nullptr);
    }
    write_file(request.build_directory / "build.ninja", graph.str());

    std::vector<std::string> build{"ninja", "-C", fs::absolute(request.build_directory).string(), "-k", "0"};
    if (common.parallel_jobs != 0)
      build.insert(build.end(), {"-j", std::to_string(common.parallel_jobs)});
    result.stage = BuildStage::BuildAndInstall;
    result.build = run_command(build, request.build_directory / "vecops-build.log", common,
                               "kernels: build " + std::to_string(request.tasks.size()) + " module(s)");
    if (result.build->exit_code != 0)
      result.error = "Ninja kernel build failed";

    bool all_tasks_succeeded = result.build->exit_code == 0;
    for (std::size_t index = 0; index < request.tasks.size(); ++index) {
      auto& task = result.tasks[index];
      task.stage = result.stage;
      task.configure = result.configure;
      task.build_and_install = result.build;
      task.artifact_files = collect_artifacts(request.tasks[index].artifact_directory);
      task.kernel_library = find_kernel_library(task.artifact_files, request.tasks[index]);
      if (task.kernel_library) {
        task.success = true;
        task.stage = BuildStage::Complete;
      } else {
        task.error = result.build->exit_code == 0 ? "Ninja succeeded but the task library was not found"
                                                  : "Ninja failed before the task library was produced";
        all_tasks_succeeded = false;
      }
    }
    result.success = all_tasks_succeeded;
    if (result.success)
      result.stage = BuildStage::Complete;
    return result;
  } catch (const fs::filesystem_error& error) {
    result.error = error.what();
    return result;
  } catch (const std::exception& error) {
    result.error = error.what();
    return result;
  }
}

KernelBuildRequest Compiler::kernel_build_request() const {
  const auto& config = kernel_config_.value();
  KernelBuildRequest request;
  request.sdk = config.sdk;
  request.target_arch = config.target_arch;
  request.toolchain = config.toolchain;
  request.include_directories = config.include_directories;
  request.compile_definitions = config.compile_definitions;
  request.compile_options = config.compile_options;
  request.generated_compile_options = config.translation_unit_options;
  request.link_directories = config.link_directories;
  request.link_libraries = config.link_libraries;
  request.link_options = config.link_options;
  return request;
}

std::vector<std::string> Compiler::target_features() const {
  if (!kernel_config_)
    throw std::invalid_argument("target_features requires Compiler(KernelCompilerConfig)");
  const auto request = kernel_build_request();
  const auto sdk = resolve_sdk(request.sdk);
  const auto policy = generated_project(request, sdk, policy_path);
  std::optional<CommandResult> configuration;
  const auto rules = prepare_rules(request, sdk, rule_identity(request, sdk, policy), configuration);
  std::vector<std::string> features;
  for (const auto& name : target_macros(request, rules, true))
    if (name.starts_with("HAS_"))
      features.push_back(name);
  return features;
}

void Compiler::prepare(bool common_headers) const {
  if (!kernel_config_)
    throw std::invalid_argument("prepare requires Compiler(KernelCompilerConfig)");
  auto request = kernel_build_request();
  const auto sdk = resolve_sdk(request.sdk);
  const auto policy = generated_project(request, sdk, policy_path);
  std::optional<CommandResult> configuration;
  const auto rules = prepare_rules(request, sdk, rule_identity(request, sdk, policy), configuration);
  if (!common_headers || !supports_pch(request, rules))
    return;
  std::map<fs::path, std::string> headers;
  request.toolchain.pch = PchPolicy::Always;
  request.generated_compile_options.push_back("-ffp-contract=off");
  request.precompiled_header = dsl_header_prefix(false);
  (void)prepare_pch(request, rules, headers);
  if (target_macros(request, rules, false).contains("__ARM_FEATURE_SME")) {
    request.precompiled_header = dsl_header_prefix(true);
    (void)prepare_pch(request, rules, headers);
  }
}

std::string Compiler::batch_key() const {
  if (!kernel_config_)
    return {};
  std::ostringstream output;
  auto append = [&](std::string_view value) { output << value.size() << ':' << value << ';'; };
  auto append_path = [&](const fs::path& value) { append(fs::absolute(value).lexically_normal().string()); };
  auto append_optional_path = [&](const std::optional<fs::path>& value) {
    append(value ? fs::absolute(*value).lexically_normal().string() : std::string{});
  };
  const auto& config = *kernel_config_;
  output << static_cast<int>(config.sdk.layout) << ';';
  append_path(config.sdk.path);
  append_path(config.work_directory);
  append(config.target_arch.value_or(std::string{}));
  append_path(config.toolchain.cmake_program);
  append_optional_path(config.toolchain.c_compiler);
  append_optional_path(config.toolchain.cxx_compiler);
  append_optional_path(config.toolchain.toolchain_file);
  append(config.toolchain.generator.value_or(std::string{}));
  append(config.toolchain.build_type);
  append(config.toolchain.configuration_cache.string());
  append(config.toolchain.installed_configuration_cache.string());
  append(config.toolchain.configuration_identity);
  append(std::to_string(static_cast<int>(config.toolchain.pch)));
  for (const auto& [name, value] : config.toolchain.environment) {
    append(name);
    append(value);
  }
  for (const auto& path : config.include_directories)
    append_path(path);
  for (const auto& value : config.compile_definitions)
    append(value);
  append(std::to_string(config.compile_options.size()));
  for (const auto& value : config.compile_options)
    append(value);
  append(std::to_string(config.translation_unit_options.size()));
  for (const auto& value : config.translation_unit_options)
    append(value);
  for (const auto& path : config.link_directories)
    append_path(path);
  for (const auto& value : config.link_libraries)
    append(value);
  for (const auto& value : config.link_options)
    append(value);
  return output.str();
}

} // namespace vecops::compiler
