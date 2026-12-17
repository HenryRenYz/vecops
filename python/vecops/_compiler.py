# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Python-facing compiler configuration and lazy native-tool discovery.

The public :class:`Compiler` owns cache policy and reproducible CMake inputs;
ARM snapshots attest scalable-vector compiler compatibility with a bounded,
cached probe before artifact identity is computed. ``cache-only`` replays that
attestation and remains usable without CMake or a C/C++ compiler.
"""

from __future__ import annotations

import os
import shutil
import sys
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path

from . import _C

_BUILD_API_VERSION = 17


def require_native_build_api() -> None:
  """Reject an editable Python/native extension version mismatch clearly."""
  actual = getattr(_C, "build_api_version", 0)
  required_symbols = (
    "KernelBuildBatchRequest",
    "BuildBatchResult",
    "prepare_batch",
    "native_thread_pool_address",
    "native_thread_pool_begin_active",
    "native_thread_pool_end_active",
    "cpu_thread_pool_capacity",
    "cpu_thread_limit",
    "memory_event_callback_address",
    "_worker_buffer_alignment",
    "content_watch_epoch",
    "prepare_operator_plan",
    "_begin_artifact_read_only",
    "_end_artifact_read_only",
    "_artifact_read_only",
  )
  missing = [name for name in required_symbols if not hasattr(_C, name)]
  if not hasattr(getattr(_C, "KernelDef", None), "runtime_parallelism"):
    missing.append("KernelDef.runtime_parallelism")
  if not hasattr(getattr(_C, "ToolchainSpec", None), "installed_configuration_cache"):
    missing.append("ToolchainSpec.installed_configuration_cache")
  if not hasattr(getattr(_C, "Operator", None), "_from_installed"):
    missing.append("Operator._from_installed")
  if actual == _BUILD_API_VERSION and not missing:
    return
  package = Path(__file__).resolve().parent
  source = package.parents[1]
  if (source / "CMakeLists.txt").is_file():
    repair = f"python -m pip install -e {source} --no-build-isolation"
  else:
    repair = "reinstall vecops so its Python package and native extension come from the same build"
  detail = f"build API {actual}, expected {_BUILD_API_VERSION}"
  if missing:
    detail += f"; missing {', '.join(missing)}"
  raise RuntimeError(
    f"vecops Python sources and vecops._C are out of sync ({_C.__file__}; {detail}). Repair with: {repair}"
  )


def default_cache_dir() -> Path:
  """Return the platform user-cache root used when no explicit path is given.

  ``VECOPS_CACHE_DIR`` wins.  This function only calculates a path; it never
  creates the directory.
  """
  override = os.environ.get("VECOPS_CACHE_DIR")
  if override:
    return Path(override).expanduser()
  if sys.platform == "darwin":
    return Path.home() / "Library" / "Caches" / "vecops"
  if os.name == "nt":
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "vecops" / "Cache"
  return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vecops"


@contextmanager
def cached_artifact_execution():
  """Allow only existing native artifacts across all threads in this process."""
  require_native_build_api()
  _C._begin_artifact_read_only()
  try:
    yield
  finally:
    _C._end_artifact_read_only()


def _tool(explicit: str | os.PathLike[str] | None, environment: str, candidates: tuple[str, ...],
          *, environ=None) -> Path:
  """Locate one executable without dereferencing its driver-name symlink.

  Compiler drivers use ``argv[0]`` semantics: resolving ``clang++`` to the
  underlying ``clang`` binary can suppress automatic C++ runtime linkage.
  Return an absolute path, but deliberately preserve the selected basename.
  """
  environ = os.environ if environ is None else environ
  search = environ.get("PATH", os.defpath)
  requested = str(explicit) if explicit is not None else environ.get(environment)
  if requested:
    resolved = shutil.which(requested, path=search)
    if resolved:
      return Path(resolved).absolute()
    path = Path(requested).expanduser()
    if path.is_file():
      return path.absolute()
    raise FileNotFoundError(f"cannot find {environment} compiler {requested!r}")
  for candidate in candidates:
    if resolved := shutil.which(candidate, path=search):
      return Path(resolved).absolute()
  raise FileNotFoundError(f"cannot find any of {', '.join(candidates)}; pass {environment.lower()}= explicitly")


def _sdk() -> tuple[Path, _C.SdkLayout]:
  """Locate the wheel SDK first, then the source tree used by editable installs."""
  package = Path(__file__).resolve().parent
  installed = package / "_sdk"
  if (installed / "lib" / "cmake" / "Vecops" / "VecopsConfig.cmake").is_file():
    return installed, _C.SdkLayout.package
  source = package.parents[1]
  if (source / "CMakeLists.txt").is_file() and (source / "include" / "vecops" / "Kernel.h").is_file():
    return source, _C.SdkLayout.source_tree
  raise RuntimeError("the vecops compiler SDK is missing from this installation")


_CACHE_MODES = {
  "cache-only": _C.ArtifactCacheMode.cache_only,
  "read-write": _C.ArtifactCacheMode.read_write,
  "compile-only": _C.ArtifactCacheMode.compile_only,
}

_INCLUDE_PATH_ENV = ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH")
_INCLUDE_PATH_FLAGS = {"-I", "-iquote", "-isystem", "-idirafter"}

_TOOLCHAIN_ENV = frozenset({
  "PATH", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS", *_INCLUDE_PATH_ENV,
  "LIBRARY_PATH", "LD_LIBRARY_PATH", "SDKROOT", "CONDA_BUILD_SYSROOT", "OpenMP_ROOT",
  "GCC_EXEC_PREFIX", "COMPILER_PATH", "MACOSX_DEPLOYMENT_TARGET", "PKG_CONFIG",
  "PKG_CONFIG_PATH", "PKG_CONFIG_LIBDIR", "PKG_CONFIG_SYSROOT_DIR",
})
_NON_BUILD_CMAKE_ENV = frozenset({
  "CMAKE_BUILD_PARALLEL_LEVEL", "CMAKE_MESSAGE_LOG_LEVEL", "CMAKE_COLOR_DIAGNOSTICS",
})


def _toolchain_environment(environment, base, ambient_base):
  merged = {**os.environ, **environment}
  if "PATH" in merged:
    merged["PATH"] = os.pathsep.join(dict.fromkeys(merged["PATH"].split(os.pathsep)))
  if path := merged.get("CMAKE_TOOLCHAIN_FILE"):
    path_base = base if "CMAKE_TOOLCHAIN_FILE" in environment else ambient_base
    merged["CMAKE_TOOLCHAIN_FILE"] = _absolute_include_path(path, path_base)
  return merged


def _toolchain_environment_key(environment, explicit=()):
  return tuple(sorted((name, value) for name, value in environment.items()
    if (name in _TOOLCHAIN_ENV or name.startswith("CMAKE_") or name in explicit)
    and name not in _NON_BUILD_CMAKE_ENV
    and not (name.startswith("CMAKE_") and name.endswith("_LAUNCHER"))
    and name not in {"CC", "CXX", "CMAKE", "VECOPS_CACHE_DIR", "VECOPS_BUILD_CPU_LIST"}))


def _absolute_include_path(value: str, base: Path) -> str:
  path = Path(value or ".").expanduser()
  return str((path if path.is_absolute() else base / path).resolve())


def _normalize_include_flags(flags, base: Path):
  normalized = []
  index = 0
  while index < len(flags):
    flag = flags[index]
    if flag in _INCLUDE_PATH_FLAGS:
      if index + 1 >= len(flags):
        raise ValueError(f"include flag {flag!r} requires a path argument")
      normalized.extend((flag, _absolute_include_path(flags[index + 1], base)))
      index += 2
      continue
    if flag.startswith("-I") and len(flag) > 2:
      normalized.append("-I" + _absolute_include_path(flag[2:], base))
    else:
      normalized.append(flag)
    index += 1
  return tuple(normalized)


def _normalize_include_environment(environment, process_environment, base: Path, ambient_base: Path):
  from shlex import join, split

  result = dict(environment)
  for variable in (*_INCLUDE_PATH_ENV, "CXXFLAGS"):
    value = result.get(variable, process_environment.get(variable, ""))
    path_base = base if variable in environment else ambient_base
    if variable == "CXXFLAGS":
      result[variable] = join(_normalize_include_flags(split(value), path_base))
    else:
      result[variable] = (
        os.pathsep.join(_absolute_include_path(entry, path_base) for entry in value.split(os.pathsep)) if value else ""
      )
  return result


def _include_flag_paths(flags, base: Path):
  paths = []
  arguments = iter(_normalize_include_flags(tuple(flags), base))
  for flag in arguments:
    if flag in _INCLUDE_PATH_FLAGS:
      paths.append(Path(next(arguments)))
    elif flag.startswith("-I") and len(flag) > 2:
      paths.append(Path(flag[2:]))
  return tuple(paths)


class Compiler:
  """Shared JIT toolchain, source-SDK, and artifact-cache policy.

  Args:
    target: Vecops kernel target architecture; ``"native"`` selects ``Native``
      unless ``VECOPS_TARGET_ARCH`` overrides the process default.
    cache_dir: Persistent artifact root. Defaults below :func:`default_cache_dir`.
    cache_mode: ``"cache-only"``, ``"read-write"``, or ``"compile-only"``.
    build_dir: Root for disposable CMake attempts, separate from artifacts.
    cc, cxx, cmake: Explicit native tools; otherwise environment then PATH wins.
    generator: CMake generator. Defaults to ``CMAKE_GENERATOR``, then Ninja
      when available, otherwise CMake's platform default.
    jobs: Maximum CMake parallel jobs, or a conservative host-derived default.
    verbose: Compatibility alias for output="verbose".
    output: "quiet", concise "progress" (default), or full "verbose" logs.
    environment: Additional environment variables inherited by CMake children.
    cache_namespace: Separates incompatible target/toolchain/SDK cache populations.
    include_dirs, cflags: Extra compile inputs for user kernel source.
    library_dirs, libraries, ldflags: Extra link inputs for user kernel source.

  Cache-only access neither resolves tools nor creates a cache/build directory.
  The object is reusable, but concurrent first compilation through one instance
  is delegated to the native provider's synchronization policy.
  """

  def __init__(
    self,
    *,
    target: str = "native",
    cache_dir: str | os.PathLike[str] | None = None,
    cache_mode: str = "read-write",
    build_dir: str | os.PathLike[str] | None = None,
    cc: str | os.PathLike[str] | None = None,
    cxx: str | os.PathLike[str] | None = None,
    cmake: str | os.PathLike[str] | None = None,
    generator: str | None = None,
    jobs: int | None = None,
    verbose: bool = False,
    output: str = "progress",
    environment: Mapping[str, str] | None = None,
    cache_namespace: str | None = None,
    include_dirs=(),
    cflags=(),
    library_dirs=(),
    libraries=(),
    ldflags=(),
  ) -> None:
    from shlex import split

    try:
      self.cache_mode = _CACHE_MODES[cache_mode]
    except KeyError as error:
      raise ValueError(f"unknown cache mode {cache_mode!r}") from error
    self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir() / "artifacts"
    self.definition_cwd = Path.cwd().resolve()
    self._ambient_toolchain_base = self.definition_cwd
    if toolchain_base := os.environ.get("VECOPS_TOOLCHAIN_BASE"):
      base = Path(toolchain_base).expanduser()
      if not base.is_absolute() or not base.is_dir():
        raise ValueError("VECOPS_TOOLCHAIN_BASE must name an existing absolute directory")
      self._ambient_toolchain_base = base.resolve()
    default_build = Path(os.environ.get("VECOPS_BUILD_DIR", default_cache_dir() / "builds"))
    self.build_dir = Path(build_dir).expanduser() if build_dir is not None else default_build
    target_override = os.environ.get("VECOPS_TARGET_ARCH")
    selected_target = target_override if target.lower() == "native" and target_override else target
    self.target = "Native" if selected_target.lower() == "native" else selected_target
    self.cc = cc
    self.cxx = cxx
    self.cmake = cmake
    self.generator = generator
    self.jobs = jobs
    self.verbose = verbose
    if output not in ("quiet", "progress", "verbose"):
      raise ValueError("output must be quiet, progress or verbose")
    self.output = "verbose" if verbose else output
    self.build_events = []
    supplied_environment = dict(environment or {})
    self.environment = _normalize_include_environment(
      supplied_environment, os.environ, self.definition_cwd, self._ambient_toolchain_base)
    # Retain the legacy namespace as a user-visible population label. Artifact
    # compatibility is now governed by full content/build identities, not bumps.
    self.cache_namespace = cache_namespace or f"python-sdk-v13;target={self.target}"
    self.include_dirs = tuple(
      Path(path).expanduser()
      if Path(path).expanduser().is_absolute()
      else self.definition_cwd / Path(path).expanduser()
      for path in include_dirs
    )
    self.include_dirs = tuple(path.resolve() for path in self.include_dirs)
    self.cflags = _normalize_include_flags(tuple(cflags), self.definition_cwd)
    self._translation_unit_cflags = ()
    explicit_include_roots = set(self.include_dirs)
    explicit_include_roots.update(_include_flag_paths(self.cflags, self.definition_cwd))
    explicit_include_roots.update(_include_flag_paths(split(self.environment["CXXFLAGS"]), self.definition_cwd))
    implicit_include_roots = set()
    effective_environment = {**os.environ, **supplied_environment}
    for variable in _INCLUDE_PATH_ENV:
      value = effective_environment.get(variable, "")
      if not value:
        continue
      base = self.definition_cwd if variable in supplied_environment else self._ambient_toolchain_base
      for entry in value.split(os.pathsep):
        if entry:
          explicit_include_roots.add(Path(_absolute_include_path(entry, base)))
        else:
          implicit_include_roots.add(base)
    self._source_include_inventory_excludes = tuple(sorted(implicit_include_roots - explicit_include_roots))
    self.library_dirs = tuple(Path(path).expanduser().resolve() for path in library_dirs)
    self.libraries = tuple(libraries)
    self.ldflags = tuple(ldflags)
    self._native_compiler: _C.Compiler | None = None
    self._vector_state = None
    self._is_snapshot = False

  @property
  def vector_state(self):
    """Current calling-thread lengths, or the immutable elaboration snapshot."""
    if self._vector_state is not None:
      return self._vector_state
    from ._arm_vector_state import get_vector_state

    return get_vector_state()

  def snapshot(self):
    """Freeze per-thread ISA state without changing the user's compiler object.

    A compiler can be reused by factories in processes/threads with different
    VL/SVL. Operators retain a frozen copy, so pending batches never silently
    pick up a later setting. ARM snapshots also freeze the experimentally
    selected scalable-sinking compatibility flag in source/DSL cache identity.
    Build event storage remains shared for inspection.
    """
    mode = _C.ArtifactCacheMode.cache_only if _C._artifact_read_only() else self.cache_mode
    if self._is_snapshot:
      if mode == self.cache_mode:
        return self
      import copy

      result = copy.copy(self)
      result.cache_mode = mode
      result._native_compiler = None
      return result
    state = self.vector_state
    import copy

    result = copy.copy(self)
    result.environment = dict(self.environment)
    result.cache_mode = mode
    result._vector_state = state
    result._native_compiler = None
    result._is_snapshot = True
    from ._compiler_compat import scalable_sink_flags

    result.cflags = (*result.cflags, *scalable_sink_flags(result))
    return result

  def is_environment_current(self):
    if self._vector_state is None:
      return True
    from ._arm_vector_state import get_vector_state

    return get_vector_state() == self._vector_state

  def _configuration_policy(self):
    """Project policy before translation-unit-only overrides are applied."""
    options = self._translation_unit_cflags
    if not options:
      return self
    from copy import copy

    if self.cflags[-len(options):] != options:
      raise ValueError("translation-unit options must follow the configured flags")
    result = copy(self)
    result.cflags = self.cflags[:-len(options)]
    result._translation_unit_cflags = ()
    result._native_compiler = None
    return result

  def _kernel_target_options(self):
    """Effective target, flags, and definitions for a generated translation unit."""
    target, options, definitions = self.target, self.cflags, ()
    state = self.vector_state
    if target.lower() != "scalar" and state.sve_bytes is not None:
      # Keep streaming and ordinary SVE sizeless when VL and SVL differ.
      options = (*options, "-msve-vector-bits=scalable")
      definitions = (f"VECOPS_KERNEL_SVE_BYTES={state.sve_bytes}",)
      if state.sme_bytes is not None:
        definitions += (
          f"VECOPS_KERNEL_SME_BYTES={state.sme_bytes}",
          f"VECOPS_TARGET_FIXED_STREAMING_SVE_BITS={state.sme_bytes * 8}",
        )
      if target in {"NativeFixedSVE", "NativeFixedStreamingSVE"}:
        target = "Native"
    return target, options, definitions

  def _effective_environment(self):
    return _toolchain_environment(self.environment, self.definition_cwd, self._ambient_toolchain_base)

  def _cmake_generator(self, environment=None):
    environment = self._effective_environment() if environment is None else environment
    generator = self.generator or environment.get("CMAKE_GENERATOR")
    return generator or "Ninja"

  def _build_tools(self, environment):
    return tuple(
      _tool(getattr(self, attribute), variable, choices, environ=environment)
      for attribute, variable, choices in (
        ("cc", "CC", ("clang", "gcc")), ("cxx", "CXX", ("clang++", "g++")),
        ("cmake", "CMAKE", ("cmake",)),
      )
    )

  def _native_config(self) -> _C.KernelCompilerConfig:
    """Resolve and return the native build policy shared by all task kinds."""
    from ._identity import compiler_identity

    sdk_path, sdk_layout = _sdk()
    sdk = _C.SdkSpec()
    sdk.path = sdk_path
    sdk.layout = sdk_layout
    toolchain = _C.ToolchainSpec()
    environment = self._effective_environment()
    toolchain.c_compiler, toolchain.cxx_compiler, toolchain.cmake_program = self._build_tools(environment)
    toolchain.generator = self._cmake_generator(environment)
    if path := environment.get("CMAKE_TOOLCHAIN_FILE"):
      toolchain.toolchain_file = Path(path)
    from ._installation import configuration_caches
    writable, installed = configuration_caches(
      default_cache_dir().absolute() / "kernel-toolchains-v1", self.vector_state.env_token)
    toolchain.configuration_cache = writable
    if installed is not None:
      toolchain.installed_configuration_cache = installed
    # BuildSession may return an attestation computed by another equivalent
    # Compiler. Read the returned value instead of per-instance state.
    project_policy = self._configuration_policy()
    toolchain.configuration_identity = compiler_identity(project_policy)
    from ._build_session import build_parallelism, current_build_session
    session = current_build_session()
    # A compiler's setting is a maximum. A build session can grant a smaller
    # pool when it first materializes an operator declared outside that session.
    jobs = min(self.jobs, session.parallelism) if self.jobs and session else self.jobs
    toolchain.parallel_jobs = build_parallelism(jobs or None)
    from ._build_session import compiler_launcher_environment
    scheduling = session.compiler_environment(self.environment) if session else compiler_launcher_environment(self.environment)
    toolchain.environment = {"VECOPS_CACHE_DIR": str(default_cache_dir().absolute()),
                             **self.environment, **scheduling}
    toolchain.output_mode = self.output
    import weakref

    reference = weakref.ref(self)

    def observe(event):
      selected = reference()
      if selected is not None:
        selected._observe_build(event)

    toolchain.observer = observe
    config = _C.KernelCompilerConfig()
    config.sdk = sdk
    config.toolchain = toolchain
    config.work_directory = self.build_dir
    config.target_arch, config.compile_options, config.compile_definitions = project_policy._kernel_target_options()
    config.translation_unit_options = self._translation_unit_cflags
    config.include_directories = self.include_dirs
    config.link_directories = self.library_dirs
    config.link_libraries = self.libraries
    config.link_options = self.ldflags
    session = current_build_session()
    if session is not None and session.reuse_sdk and sdk_layout == _C.SdkLayout.source_tree:
      from ._sdk_cache import prepared_sdk
      config.sdk = prepared_sdk(self, config.sdk, toolchain)
    return config

  def prepare(self, *, common_headers=False):
    """Configure this toolchain once for later kernel builds."""
    from ._build_session import build_frontier

    with build_frontier("kernel-toolchain", validate=False):
      self.snapshot().build_backend.prepare(common_headers)

  def _observe_build(self, event):
    import time

    from ._build_session import current_build_session

    session = current_build_session()
    if session is not None and event.state == 'started':
      session._unseal()
    if session is not None and event.state == 'finished':
      # Observers must not throw. The next provider input validator performs
      # the byte check before publishing, once for the whole native frontier.
      session._publication_check_required = True
      if event.phase.startswith("kernels: build") and event.exit_code == 0:
        from ._build_cost import observe_batch
        session.costs.update(observe_batch(event.log_path))

    record = {
        "phase": event.phase,
        "state": event.state,
        "log_path": str(event.log_path),
        "elapsed_seconds": event.elapsed_seconds,
        "exit_code": event.exit_code,
        "timestamp_ns": time.time_ns(),
    }
    self.build_events.append(record)
    if session is not None and event.state == "finished":
      session.events.append(dict(kind="native-build-command", **record))

  @property
  def build_backend(self) -> _C.Compiler:
    """Return the native batch builder even for cache-only kernel providers."""
    if _C._artifact_read_only():
      raise ImportError("cache-only execution cannot initialize a build backend")
    state = self.vector_state
    if not self._is_snapshot and (state.sve_bytes is not None or state.sme_bytes is not None):
      return self.snapshot().build_backend
    require_native_build_api()
    if self._native_compiler is None:
      self._native_compiler = _C.Compiler(self._native_config())
    return self._native_compiler

  @property
  def native(self) -> _C.Compiler | None:
    """Return the lazily-created raw compiler, or ``None`` for cache-only mode.

    Accessing this property in a build-capable mode resolves the SDK and native
    tools and may raise :class:`FileNotFoundError`. In a BuildSession it may
    prepare the shared SDK package; kernel artifacts remain lazy.
    """
    if self.cache_mode == _C.ArtifactCacheMode.cache_only:
      return None
    return self.build_backend

  def operator(self, source, kernel_def, *, recipe_id: str | None = None):
    """Create an :class:`~vecops.Operator` backed by one ``__kernel__`` source file."""
    from ._operator import Operator

    return Operator(source, kernel_def, self, recipe_id=recipe_id)


__all__ = ["Compiler", "default_cache_dir"]
