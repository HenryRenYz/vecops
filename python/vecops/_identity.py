# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Content-addressed build inputs, shared by source kernels and bridges.

Checks run at lookup/elaboration, never on a prepared kernel's execution path.
Directory inventories deliberately invalidate on new/shadowing headers. The
cache-only reader uses an existing toolchain attestation without discovering or
executing tools; ambiguous attestations require selecting an installed tool.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import types
import weakref
from pathlib import Path

try:
  import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
  fcntl = None


def digest(value):
  return hashlib.sha256(repr(value).encode()).hexdigest()


_trace_lock = threading.Lock()
_code_cache_lock = threading.RLock()
_code_digests = {}


def _reset_trace_lock_after_fork():
  global _trace_lock, _code_cache_lock
  _trace_lock = threading.Lock()
  _code_cache_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
  os.register_at_fork(after_in_child=_reset_trace_lock_after_fork)


def _write_build_input_trace(event, *, compiler=None):
  """Append one opt-in, secret-free build-input diagnostic JSONL record."""
  if compiler is not None:
    from . import _C

    if compiler.cache_mode == _C.ArtifactCacheMode.cache_only:
      return
  configured = os.environ.get("VECOPS_BUILD_INPUT_TRACE")
  if not configured:
    return
  path = Path(configured).expanduser()
  if not path.is_absolute():
    raise ValueError("VECOPS_BUILD_INPUT_TRACE must be an absolute path")
  if not path.parent.is_dir():
    raise ValueError("VECOPS_BUILD_INPUT_TRACE parent directory must already exist")
  payload = (json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n").encode()
  with _trace_lock:
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
    try:
      if fcntl is not None:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
      view = memoryview(payload)
      while view:
        view = view[os.write(descriptor, view) :]
    finally:
      if fcntl is not None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
      os.close(descriptor)


def _input_records(inputs):
  """Flatten source_inputs output into path-to-identity records."""
  files, roots = inputs
  result = {path: identity for path, identity in files}
  for root_records in roots:
    result.update(root_records)
  return result


def _source_input_diff(before, after, *, limit=32):
  """Return a bounded path diff without re-reading or re-hashing inputs."""
  old, new = _input_records(before), _input_records(after)
  changed = [
    {"path": path, "before": old.get(path), "after": new.get(path)}
    for path in sorted(old.keys() | new.keys())
    if old.get(path) != new.get(path)
  ]
  return {"changed_count": len(changed), "paths": changed[:limit]}


def _code_identity(code):
  """Stable Python code content, independent of marshal reference/intern flags."""
  import types

  def constant(value):
    if isinstance(value, types.CodeType):
      return _code_identity(value)
    if isinstance(value, tuple):
      return tuple(constant(v) for v in value)
    if isinstance(value, frozenset):
      return tuple(sorted((constant(v) for v in value), key=repr))
    return value

  return (
    code.co_code,
    tuple(constant(v) for v in code.co_consts),
    code.co_names,
    code.co_varnames,
    code.co_freevars,
    code.co_cellvars,
    code.co_argcount,
    code.co_posonlyargcount,
    code.co_kwonlyargcount,
    code.co_flags,
    getattr(code, "co_exceptiontable", b""),
    code.co_filename,
    code.co_firstlineno,
  )


def _code_digest(code):
  """Reuse immutable code bytes; mutable callable state stays freshly read.

  Key by object identity, since CodeType equality omits some source locations.
  Weak references neither retain unloaded plugins nor allow recycled object IDs
  to reuse an earlier digest. Nonstandard mutable constants/metadata disable reuse.
  """
  token = id(code)
  with _code_cache_lock:
    previous = _code_digests.get(token)
    if previous is not None and previous[0]() is code:
      if previous[1] is not None:
        return previous[1]
      return digest(_code_identity(code))

    def immutable(value):
      if value is None or value is Ellipsis or type(value) in (bool, int, float, complex, str, bytes):
        return True
      if type(value) in (tuple, frozenset):
        return all(immutable(item) for item in value)
      if isinstance(value, types.CodeType):
        # Check original constants before encoding: a tuple subclass can have
        # a mutable iterator even when its encoded result is an ordinary tuple.
        return immutable(value.co_consts) and immutable(_code_identity(value))
      return False

    contents = _code_identity(code)
    result = digest(contents)

    def discard(reference):
      with _code_cache_lock:
        current = _code_digests.get(token)
        if current is not None and current[0] is reference:
          _code_digests.pop(token, None)

    _code_digests[token] = (weakref.ref(code, discard), result if immutable(code) else None)
    return result


def file_identity(path):
  path = Path(path)
  from ._build_session import current_build_session, snapshot_value
  from ._watch import content_hash
  name = str(path.absolute())

  def observe():
    session = current_build_session()
    if session is None or not session._validating:
      return name, content_hash(path)
    seen = session._validation_file_digests
    if name not in seen:
      value = content_hash(path)
      if len(value) == 64:
        seen[name] = value
      return name, value
    return name, seen[name]

  return snapshot_value('file', name, observe, leaf=True)


def tree_identity(path, suffixes=None, *, block_hash=False):
  from ._build_session import current_build_session, snapshot_value
  from ._watch import tree_hash
  path = Path(path).absolute()
  suffixes = frozenset(suffixes) if suffixes is not None else None
  session = current_build_session()
  parallelism = min(4, session.parallelism) if session is not None else 1
  cpus = session.hash_cpus() if session is not None else None
  key = (str(path), suffixes)
  if block_hash:
    key += ('sha256-blocks-v1',)
  def observe():
    validation = session._validation_file_digests if session is not None and session._validating else None
    return tree_hash(path, suffixes, parallelism=parallelism, cpus=cpus,
                     block_hash=block_hash, file_digests=validation)
  return snapshot_value('tree', key,
                        observe, leaf=True)


def implementation_identity():
  from ._build_session import current_build_session, snapshot_value

  session = current_build_session()
  if session is not None and session.manifest_implementation is not None:
    return session.manifest_implementation
  return snapshot_value('implementation', None, _implementation_identity)


def binary_implementation_identity():
  """Native generator/ABI identity, independent of audited runtime-only code.

  Frontend/tape caches retain implementation_identity(). Native artifacts still
  attest all generators, schemas, compiled SDK code/headers and toolchains.
  Unknown Python modules enter the binary inventory. The frontend identity
  covers the complete Python package, including runtime-only modules.
  """
  from ._build_session import snapshot_value
  return snapshot_value('binary-implementation', None, lambda:_implementation_identity(binary=True))


_RUNTIME_ONLY_PYTHON = frozenset({
    'graph/_replay.py', 'graph/_replay_scratch.py', 'graph/_resources.py',
    'graph/_metadata.py', 'graph/_template.py', 'graph/_pointwise_recipe.py', 'graph/_donation.py',
    '_prepare_cache.py',
    'distributed/_template.py', '_installed_torch.py', '_schema_bridge.py',
    '_torch_bridge_build.py', '_torch_openmp.py', '_torch_pool.py', 'workspace_observer.py',
})


def _implementation_identity(*, binary=False):
  from ._compiler import _sdk

  sdk, layout = _sdk()
  package = Path(__file__).parent
  import sys

  from . import _C

  if binary:
    from ._build_session import snapshot_value
    def native_sources():
      paths = (str(path.relative_to(package)) for path in sorted(package.rglob('*.py')) if path.is_file())
      return tuple(path for path in paths if path not in _RUNTIME_ONLY_PYTHON)

    paths = snapshot_value('binary-python-inventory', str(package), native_sources, leaf=True)
    python = ['native-python-v1', [(name, file_identity(package / name)) for name in paths]]
  else:
    python = tree_identity(package, {".py"})
  items = [sys.version, file_identity(_C.__file__), python, tree_identity(sdk / "include")]
  if layout.name == "source_tree":
    items += [tree_identity(sdk / "src"), tree_identity(sdk / "cmake"), file_identity(sdk / "CMakeLists.txt")]
  else:
    items += [tree_identity(sdk / "lib")]
  return digest(items)


def _callable_source_identity(function):
  """Reuse source resolution only inside the byte-validated build session.

  Live globals/defaults/closures are deliberately not cached. The function is
  retained by the session's leaf validator, so recycled IDs cannot alias it.
  Changed source resolution or file bytes reject publication at checkpoint.
  """
  from ._build_session import snapshot_value
  def compute():
    source=inspect.getsourcefile(function)
    return file_identity(source) if source else None
  return snapshot_value('callable-source',
      (id(function),id(function.__code__),function.__module__),compute,leaf=True,
      late_observation=True)


def callable_identity(function, *, include_state=True, global_names=None):
  """Actual callback bytecode as well as inspectable source; no qualname-only key."""
  code = getattr(function, "__code__", None)
  if code is None:
    if inspect.isbuiltin(function):
      return (function.__module__, function.__qualname__, sys.version)
    token = getattr(function, "__vecops_cache_token__", None)
    if token is None:
      # Unknown native/plugin state cannot be promised cacheable.
      return (type(function).__module__, type(function).__qualname__, os.urandom(16).hex())
    return (type(function).__qualname__, token)

  def capture_error(value, name, origin):
    raise TypeError(f"T.jit factory {function.__qualname__} reads mutable {origin} {name!r} "
                    f"of type {type(value).__qualname__}; pass its immutable specialization value as an argument")

  def freeze(value, name=None, origin="capture"):
    scalar_types = (str, bool, int, float, bytes)
    if value is None or type(value) in scalar_types or include_state and isinstance(value, scalar_types):
      if not include_state:
        return (type(value), struct.pack(">d", value) if type(value) is float else value)
      return value
    if type(value) is tuple or include_state and isinstance(value, tuple):
      items = tuple(freeze(v, name, origin) for v in value)
      return items if include_state else (tuple, items)
    if not include_state and isinstance(value, (list, dict, set, bytearray)):
      capture_error(value, name, origin)
    if isinstance(value, list):
      return tuple(freeze(v) for v in value)
    if isinstance(value, dict):
      return tuple((freeze(k), freeze(v)) for k, v in sorted(value.items(), key=lambda pair: repr(pair[0])))
    if isinstance(value, (set, frozenset)):
      return tuple(sorted((freeze(v, name, origin) for v in value), key=repr))
    if isinstance(value, Path):
      return file_identity(value)
    if hasattr(value, "canonical"):
      return value.canonical()
    if isinstance(value, type):
      return (value.__module__, value.__qualname__)
    if inspect.ismodule(value):
      return (value.__name__, getattr(value, "__version__", None))
    if inspect.isfunction(value):
      implementation = (_code_digest(value.__code__), _callable_source_identity(value))
      if include_state:
        return implementation
      # A rebind can change closure/default values while retaining bytecode.
      # Keep the binding alive in this process-local key rather than walking
      # the helper's graph or relying on a recyclable integer identity.
      return (value, implementation, freeze(getattr(value, "__vecops_cache_token__", None), name, origin))
    if inspect.isbuiltin(value):
      return (value.__module__, value.__qualname__)
    if type(value).__module__ == "vecops.language.dsl" and hasattr(value, "function"):
      return callable_identity(value.function, include_state=include_state)
    from ._compiler import Compiler

    if isinstance(value, Compiler):
      return (
        value.target,
        value.cache_namespace,
        str(value.cc),
        str(value.cxx),
        value.cflags,
        value.ldflags,
        tuple(map(str, value.include_dirs)),
        tuple(sorted(value.environment.items())),
      )
    token = getattr(value, "__vecops_cache_token__", None)
    if token is not None:
      return token if include_state else (type(value), freeze(token, name, origin))
    # DTypes/enums are immutable; a mutable closure without an explicit plugin
    # token disables memoization instead of silently caching a changing pass.
    import enum

    kind = type(value)
    if isinstance(value, enum.Enum) or include_state and kind.__module__ in ("torch", "vecops._C"):
      return (type(value).__qualname__, str(value))
    if not include_state:
      from ._dtype import is_native_dtype

      torch = sys.modules.get("torch")
      numpy = sys.modules.get("numpy")
      if (is_native_dtype(value) or torch is not None and kind is torch.dtype
          or numpy is not None and isinstance(value, numpy.dtype)):
        return (kind, str(value))
      capture_error(value, name, origin)
    return (kind.__qualname__, os.urandom(16).hex())

  if global_names is None:
    variables = inspect.getclosurevars(function)
    captures = tuple((name, freeze(value)) for name, value in sorted({**variables.globals, **variables.nonlocals}.items()))
  else:
    # JIT supplies actual global loads, excluding coincidentally named attributes.
    namespace = function.__globals__
    globals_key = tuple((name, freeze(namespace[name], name, "global")) for name in global_names if name in namespace)
    nonlocals_key = tuple((name, freeze(cell.cell_contents, name, "nonlocal"))
                         for name, cell in zip(code.co_freevars, function.__closure__ or ()))
    captures = (globals_key, nonlocals_key)
  keywords = function.__kwdefaults__
  if not include_state and keywords is not None:
    keywords = tuple(keywords.items())
  return (
    _code_digest(code),
    _callable_source_identity(function),
    getattr(function, "__vecops_cache_token__", None),
    captures,
    freeze(function.__defaults__),
    freeze(keywords),
  )


def operator_inputs(compiler, source, dependencies, translation_units):
  """Capture the include closure for every compiler-managed source operator."""
  return source_inputs(source, include_roots(compiler), (*dependencies, *translation_units),
                       definition_cwd=compiler.definition_cwd,
                       inventory_excludes=compiler._source_include_inventory_excludes)


def source_inputs(source, include_dirs=(), dependencies=(), *, definition_cwd=None, inventory_excludes=()):
  """Reuse include-closure structure inside a byte-validated BuildSession.

  Leaf bytes and inventories remain part of every checkpoint. Resolution
  guards also track newly shadowing quoted headers, including in intentionally
  excluded CWD inventories. No dependency structure is cached across sessions.
  """
  from ._build_session import snapshot_value
  source = str(source)
  include_dirs, dependencies = tuple(map(str, include_dirs)), tuple(map(str, dependencies))
  inventory_excludes = tuple(map(str, inventory_excludes))
  definition_cwd = str(definition_cwd) if definition_cwd is not None else None
  uses_cwd = (definition_cwd is None or not Path(definition_cwd).is_absolute()
              or any(not Path(path).is_absolute() for path in inventory_excludes))
  key = (source, include_dirs, dependencies, definition_cwd, inventory_excludes,
         os.getcwd() if uses_cwd else None)
  return snapshot_value('source-inputs', key, lambda: _source_inputs(
      source, include_dirs, dependencies, definition_cwd=definition_cwd,
      inventory_excludes=inventory_excludes))


def _include_candidate(path):
  exists = path.is_file()
  return str(path), exists, str(path.resolve()) if exists else None


def _source_inputs(source, include_dirs=(), dependencies=(), *, definition_cwd=None, inventory_excludes=()):
  """Conservative quoted/angle include closure plus user include inventories.

  The SDK is tracked separately in implementation_identity. System headers are
  attested by the toolchain identity. Macro-generated external includes must be
  declared through dependencies or an include directory inventory. An implicit
  CWD search root can be excluded from whole-directory inventory while its
  resolved include closure remains content-addressed.
  """
  from ._compiler import _sdk

  sdk, _ = _sdk()
  base = Path(definition_cwd).resolve() if definition_cwd is not None else Path.cwd().resolve()
  def resolve(path):
    return (base / path).resolve()

  from ._build_session import current_build_session, snapshot_value
  session = current_build_session()
  paths = (source, *dependencies, *include_dirs)
  if session is not None:
    def resolutions():
      return (tuple(str(resolve(p)) for p in paths),
              tuple(str(Path(p).resolve()) for p in inventory_excludes))
    resolved, excluded = snapshot_value(
        'source-resolution', (str(base), paths, tuple(inventory_excludes)), resolutions, leaf=True)
    resolved = tuple(map(Path, resolved))
    excluded = set(map(Path, excluded))
  else:
    resolved = tuple(map(resolve, paths))
    excluded = {Path(path).resolve() for path in inventory_excludes}
  split = 1 + len(dependencies)
  roots = resolved[split:]
  sdk_headers = sdk / "include"
  visited, inputs = set(), []

  def visit(path):
    if path in visited:
      return
    visited.add(path)
    inputs.append(file_identity(path))
    if not path.is_file():
      return
    includes = re.findall(r'^\s*#\s*include\s*([<"])([^>"\n]+)[>"]', path.read_text(errors="replace"), re.MULTILINE)
    for delimiter, name in includes:
      # Only quoted includes search the including file's directory. In
      # particular, an unrelated sibling must not hide an angle include
      # selected from the implicit cwd search root whose inventory we omit.
      search = (path.parent, *roots, sdk_headers) if delimiter == '"' else (*roots, sdk_headers)
      found = None
      if session is not None:
        def resolution(search=search, name=name):
          candidates = []
          for root in search:
            candidate = root / name
            observation = snapshot_value('include-candidate', candidate,
                lambda: _include_candidate(candidate), share_during_validation=True)
            candidates.append(observation)
            if observation[1]:
              break
          return tuple(candidates)
        candidates = snapshot_value('include-search', (tuple(map(str, search)), name), resolution, leaf=True)
        if candidates and candidates[-1][1]:
          found = Path(candidates[-1][2])
      else:
        for include_base in search:
          candidate = include_base / name
          if candidate.is_file():
            found = candidate.resolve()
            break
      if found is not None and not found.is_relative_to(sdk_headers):
        visit(found)

  for path in resolved[:split]:
    visit(path)
  inventories = tuple(tree_identity(root) for root in roots if root not in excluded)
  return (tuple(sorted(inputs)), inventories)


def include_roots(compiler):
  """Reuse a compiler policy's search roots until the next build checkpoint."""
  from ._build_session import snapshot_value
  from ._compiler import _INCLUDE_PATH_ENV

  base = compiler.definition_cwd
  directories = tuple(compiler.include_dirs)
  flags = tuple(compiler.cflags)
  cxxflags = compiler.environment.get("CXXFLAGS", "")
  environment_paths = tuple(compiler.environment[name] for name in _INCLUDE_PATH_ENV)
  key = (base, directories, flags, cxxflags, environment_paths)
  # Canonical paths can change when a symlink in a search directory changes.
  # Re-resolve the original policy at every checkpoint, including cache hits.
  return snapshot_value('include-roots', key, lambda: _include_roots(*key), leaf=True)


def _include_roots(base, directories, flags, cxxflags, environment_paths):
  from shlex import split

  from ._compiler import _absolute_include_path, _normalize_include_flags

  roots = list(directories)
  arguments = iter(_normalize_include_flags((*split(cxxflags), *flags), base))
  for arg in arguments:
    if arg in ("-I", "-isystem", "-iquote", "-idirafter"):
      roots.append(Path(next(arguments)))
    elif arg.startswith("-I") and len(arg) > 2:
      roots.append(Path(arg[2:]))
  for value in environment_paths:
    if value:
      roots.extend(Path(_absolute_include_path(path, base)) for path in value.split(os.pathsep))
  return tuple(dict.fromkeys(roots))


def compiler_identity(compiler):
  """Persist the full build policy; output/jobs/build paths are presentation only."""
  from ._build_session import snapshot_value
  from ._compiler import _toolchain_environment_key
  from .language._compiler.cache import _compiler_key
  environment = compiler._effective_environment()
  build_environment = _toolchain_environment_key(environment, compiler.environment)
  custom_environment = digest(sorted(environment.items())) if environment.get('CMAKE_TOOLCHAIN_FILE') else None
  key = (_compiler_key(compiler), str(compiler.definition_cwd), compiler.cache_mode,
         build_environment, custom_environment, tuple(environment.get(name) for name in ('CC', 'CXX', 'CMAKE')))
  return snapshot_value('compiler', key, lambda: _compiler_identity(compiler, environment, build_environment))


def cmake_toolchain_inputs(compiler, environment, tools):
  """Attest the input files CMake loads for an explicit toolchain."""
  from . import _C
  from ._cache_lock import file_lock
  import subprocess

  toolchain = environment.get('CMAKE_TOOLCHAIN_FILE')
  if not toolchain:
    return None
  # A custom script can read environment variables beyond CMake's own
  # conventions. Keep only the digest of those values on disk.
  seed = digest((file_identity(toolchain), tuple(map(file_identity, tools)), compiler._cmake_generator(environment),
                 sorted(environment.items())))
  store = compiler.cache_dir / 'identities' / 'cmake-toolchain'
  receipt = store / f'{seed}.json'

  def read():
    try:
      recorded = tuple(tuple(item) for item in json.loads(receipt.read_text()))
      if recorded and all(file_identity(path)[1] == checksum for path, checksum in recorded):
        return recorded
    except (OSError, ValueError, TypeError):
      pass
    return None

  if records := read():
    return seed, records
  if compiler.cache_mode == _C.ArtifactCacheMode.cache_only or _C._artifact_read_only():
    raise ImportError('cache-only execution has no current CMake toolchain input receipt')
  store.mkdir(parents=True, exist_ok=True)
  with file_lock(receipt.with_suffix('.lock'), ready=read):
    if records := read():
      return seed, records
    cc, cxx, cmake = tools
    with tempfile.TemporaryDirectory(prefix='configure-', dir=store) as temporary:
      project = Path(temporary)
      build = project / 'build'
      query = build / '.cmake/api/v1/query'
      query.mkdir(parents=True)
      (query / 'cmakeFiles-v1').touch()
      (project / 'CMakeLists.txt').write_text(
          'cmake_minimum_required(VERSION 3.22)\nproject(VecOpsToolchain LANGUAGES C CXX)\n')
      command = [str(cmake), '-S', str(project), '-B', str(build), '-G', compiler._cmake_generator(environment),
                 '-DCMAKE_BUILD_TYPE=Release', f'-DCMAKE_C_COMPILER={cc}', f'-DCMAKE_CXX_COMPILER={cxx}',
                 f'-DCMAKE_TOOLCHAIN_FILE={toolchain}']
      result = subprocess.run(command, env=environment, cwd=compiler.definition_cwd, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
      if result.returncode:
        raise RuntimeError(f'CMake toolchain input attestation failed:\n{result.stdout}')
      response, = (build / '.cmake/api/v1/reply').glob('cmakeFiles-v1-*.json')
      inputs = {Path(toolchain)}
      for item in json.loads(response.read_text())['inputs']:
        path = (project / item['path']).absolute()
        if not item.get('isGenerated') and not path.is_relative_to(project):
          inputs.add(path)
      records = tuple(file_identity(path) for path in sorted(inputs))
      pending = project / 'toolchain.json'
      pending.write_text(json.dumps(records))
      pending.replace(receipt)
    return seed, records


def _compiler_identity(compiler, environment, build_environment):
  from . import _C

  generator = compiler._cmake_generator(environment)
  tools_for_configure = compiler._build_tools(environment) if environment.get("CMAKE_TOOLCHAIN_FILE") else None
  toolchain_file = cmake_toolchain_inputs(compiler, environment, tools_for_configure)
  policy = (
    compiler.target,
    compiler.vector_state.env_token,
    compiler.cache_namespace,
    tuple(map(str, compiler.include_dirs)),
    compiler.cflags,
    tuple(map(str, compiler.library_dirs)),
    compiler.libraries,
    compiler.ldflags,
    generator,
    build_environment,
    toolchain_file,
  )
  sdk_identity = binary_implementation_identity()
  libraries = []
  for name in compiler.libraries:
    p = Path(name)
    if p.is_file():
      libraries.append(file_identity(p))
    else:
      for root in compiler.library_dirs:
        for ext in (".so", ".a", ".dylib"):
          candidate = root / f"lib{name}{ext}"
          if candidate.is_file():
            libraries.append(file_identity(candidate))
  config_key = digest((policy, sdk_identity, libraries))
  attestation = compiler.cache_dir / "identities" / f"{config_key}.json"
  if compiler.cache_mode == _C.ArtifactCacheMode.cache_only or _C._artifact_read_only():
    if not attestation.is_file():
      raise ImportError("cache-only execution has no matching build-input attestation")
    records = json.loads(attestation.read_text())
    if len(records) != 1:
      raise ImportError("cache-only build identity is ambiguous across toolchains; select a unique cache namespace")
    return records[0]["identity"]
  cc, cxx, cmake = tools_for_configure or compiler._build_tools(environment)
  tools = tuple(map(file_identity, (cc, cxx, cmake)))
  if ninja := shutil.which("ninja", path=environment.get("PATH", os.defpath)):
    tools += (file_identity(ninja),)
  if pkg_config := shutil.which(environment.get("PKG_CONFIG", "pkg-config"),
                                 path=environment.get("PATH", os.defpath)):
    tools += (file_identity(pkg_config),)
  import shlex
  from ._build_session import snapshot_value

  # Share the driver observations across operators that differ only in their
  # source/include roots or linked libraries. Each compiler still projects
  # those observations through its own include and link policy.
  flags = (*shlex.split(environment.get("CXXFLAGS", "")), *compiler.cflags)
  definition_cwd = compiler.definition_cwd
  driver_key = (str(cxx), flags, str(definition_cwd), tuple(sorted(environment.items())))
  search_paths, runtime_paths, program_paths = snapshot_value('compiler-driver', driver_key,
      lambda: _driver_inputs(cxx, flags, definition_cwd, environment))
  user_roots = {str(root) for root in include_roots(compiler)}
  system_roots = tuple((line, tree_identity(definition_cwd / line))
      for line in search_paths if str((definition_cwd / line).resolve()) not in user_roots)
  system = tuple(records for _, records in system_roots)
  linked_runtime = [file_identity(path) for path in runtime_paths]
  driver_tools = [file_identity(path) for path in program_paths]
  import platform

  hardware = platform.machine()
  if compiler.target.lower().startswith("native"):
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
      hardware += "\n" + "\n".join(
        line for line in cpuinfo.read_text().splitlines() if line.startswith(("flags", "Features", "model name"))
      )
  identity = digest(
    (
      config_key,
      tools,
      system,
      linked_runtime,
      driver_tools,
      hardware,
      generator,
    )
  )
  components = {
    "config_key": config_key,
    "tools": [{"path": path, "content": content} for path, content in tools],
    "system_roots": [
      {
        "path": root,
        "tree_digest": digest(records),
        "unreadable": [
          {"path": path, "identity": value}
          for path, value in records
          if isinstance(value, str) and value.startswith("unreadable:")
        ][:16],
      }
      for root, records in system_roots
    ],
    "linked_runtime": [{"path": path, "content": content} for path, content in linked_runtime],
    "driver_tools": [{"path": path, "content": content} for path, content in driver_tools],
    "hardware_digest": digest(hardware),
    "generator": generator,
    "toolchain_file": toolchain_file,
  }
  _write_build_input_trace(
    {"event": "compiler_identity", "identity": identity, "components": components}, compiler=compiler
  )
  if getattr(compiler, "_build_identity", None) != identity:
    compiler._native_compiler = None
    compiler._build_identity = identity
  _publish_compiler_attestation(attestation, identity, tools, components)
  return identity



def _driver_inputs(cxx, flags, cwd, environment):
  import subprocess

  def output(*arguments):
    return subprocess.run([str(cxx), *flags, *arguments], input="", text=True,
                          capture_output=True, check=True, env=environment, cwd=cwd)

  search = output("-E", "-x", "c++", "-v", "-").stderr
  match = re.search(r"#include <\.\.\.> search starts here:\n(.*?)End of search list", search, re.DOTALL)
  search_paths = tuple(line.strip() for line in match[1].splitlines()) if match else ()
  runtime_paths = tuple(path for name in ("libstdc++.so", "libgcc_s.so", "libc.so")
      if (path := cwd / output(f"-print-file-name={name}").stdout.strip()).is_file())
  program_paths = tuple(resolved for name in ("ld", "as")
      if (path := output(f"-print-prog-name={name}").stdout.strip())
      and (resolved := shutil.which(path, path=environment.get("PATH", os.defpath))))
  return search_paths, runtime_paths, program_paths


def _read_attestation(path):
  try:
    return json.loads(path.read_text())
  except FileNotFoundError:
    return []


def _publish_compiler_attestation(attestation, identity, tools, components):
  from ._cache_lock import file_lock

  # Readers see a complete old or new record because writers use atomic replace.
  def ready():
    return any(record["identity"] == identity and "components" in record
               for record in _read_attestation(attestation))

  if ready():
    return
  attestation.parent.mkdir(parents=True, exist_ok=True)
  with file_lock(attestation.with_suffix(".lock"), ready=ready):
    records = _read_attestation(attestation)
    matching = next((record for record in records if record["identity"] == identity), None)
    if matching is None:
      records.append({"identity": identity, "tools": tools})
      matching = records[-1]
    if "components" in matching:
      return
    matching["components"] = components
    descriptor, temporary = tempfile.mkstemp(prefix="identity-", dir=attestation.parent)
    try:
      with os.fdopen(descriptor, "w") as stream:
        json.dump(records, stream)
      os.replace(temporary, attestation)
    finally:
      Path(temporary).unlink(missing_ok=True)
