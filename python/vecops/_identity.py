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
  from ._build_session import snapshot_value
  from ._watch import content_hash
  return snapshot_value('file', str(path.absolute()),
                        lambda: (str(path.absolute()), content_hash(path)), leaf=True)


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
  return snapshot_value('tree', key,
      lambda: tree_hash(path, suffixes, parallelism=parallelism, cpus=cpus,
                        block_hash=block_hash), leaf=True)


def implementation_identity():
  from ._build_session import snapshot_value
  return snapshot_value('implementation', None, _implementation_identity)


def binary_implementation_identity():
  """Native generator/ABI identity, independent of audited runtime-only code.

  Frontend/tape caches retain implementation_identity(). Native artifacts still
  attest all generators, schemas, compiled SDK code/headers and toolchains.
  Unknown/new Python modules are conservative binary dependencies. Even for
  excluded runtime modules, adding/removing paths changes the inventory.
  """
  from ._build_session import snapshot_value
  return snapshot_value('binary-implementation', None, lambda:_implementation_identity(binary=True))


_RUNTIME_ONLY_PYTHON = frozenset({
    'graph/_replay.py', 'graph/_replay_scratch.py', 'graph/_replay_arena.py',
    'graph/_metadata.py', 'graph/_template.py', 'graph/_pointwise_recipe.py', 'graph/_donation.py',
    'planner/runtime.py', 'memory/_buffers.py', '_prepare_cache.py',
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
      (id(function),id(function.__code__),function.__module__),compute,leaf=True)


def callable_identity(function, *, include_state=True):
  """Actual callback bytecode as well as inspectable source; no qualname-only key."""
  code = getattr(function, "__code__", None)
  if code is None:
    if inspect.isbuiltin(function):
      import sys

      return (function.__module__, function.__qualname__, sys.version)
    token = getattr(function, "__vecops_cache_token__", None)
    if token is None:
      # Unknown native/plugin state cannot be promised cacheable.
      return (type(function).__module__, type(function).__qualname__, os.urandom(16).hex())
    return (type(function).__qualname__, token)

  def freeze(value):
    if value is None or isinstance(value, (str, bool, int, float, bytes)):
      return value
    if isinstance(value, tuple):
      return tuple(freeze(v) for v in value)
    if isinstance(value, list):
      return tuple(freeze(v) for v in value) if include_state else ("host-list",)
    if isinstance(value, dict):
      return (
        tuple((freeze(k), freeze(v)) for k, v in sorted(value.items(), key=lambda pair: repr(pair[0])))
        if include_state
        else ("host-dict",)
      )
    if isinstance(value, (set, frozenset)):
      return tuple(sorted((freeze(v) for v in value), key=repr))
    if isinstance(value, Path):
      return file_identity(value)
    if hasattr(value, "canonical"):
      return value.canonical()
    if isinstance(value, type):
      return (value.__module__, value.__qualname__)
    if inspect.ismodule(value):
      return (value.__name__, getattr(value, "__version__", None))
    if inspect.isfunction(value):
      return (_code_digest(value.__code__), _callable_source_identity(value))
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
      return token
    # DTypes/enums are immutable; a mutable closure without an explicit plugin
    # token disables memoization instead of silently caching a changing pass.
    import enum

    if isinstance(value, enum.Enum) or type(value).__module__ in ("torch", "vecops._C"):
      return (type(value).__qualname__, str(value))
    return (type(value).__qualname__, os.urandom(16).hex() if include_state else "host-object")

  variables = inspect.getclosurevars(function)
  captures = tuple((k, freeze(v)) for k, v in sorted({**variables.globals, **variables.nonlocals}.items()))
  return (
    _code_digest(code),
    _callable_source_identity(function),
    getattr(function, "__vecops_cache_token__", None),
    captures,
    freeze(function.__defaults__),
    freeze(function.__kwdefaults__),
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
  from .language._compiler.cache import _compiler_key
  key = (_compiler_key(compiler), str(compiler.definition_cwd), compiler.cache_mode,
         tuple((name, os.environ.get(name)) for name in (
             'CC', 'CXX', 'CMAKE', 'PATH', 'CMAKE_GENERATOR', 'CPATH', 'CPLUS_INCLUDE_PATH',
             'C_INCLUDE_PATH', 'LIBRARY_PATH', 'CFLAGS', 'CXXFLAGS', 'LDFLAGS', 'SDKROOT')))
  return snapshot_value('compiler', key, lambda: _compiler_identity(compiler))


def _compiler_identity(compiler):
  from . import _C
  from ._compiler import _tool

  policy = (
    compiler.target,
    compiler.vector_state.env_token,
    compiler.cache_namespace,
    tuple(map(str, compiler.include_dirs)),
    compiler.cflags,
    tuple(map(str, compiler.library_dirs)),
    compiler.libraries,
    compiler.ldflags,
    compiler.generator or os.environ.get("CMAKE_GENERATOR") or "auto",
    tuple(sorted(compiler.environment.items())),
    tuple(
      (k, compiler.environment.get(k, os.environ.get(k)))
      for k in (
        "CPATH",
        "CPLUS_INCLUDE_PATH",
        "C_INCLUDE_PATH",
        "LIBRARY_PATH",
        "CFLAGS",
        "CXXFLAGS",
        "LDFLAGS",
        "SDKROOT",
      )
    ),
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
  tools = tuple(
    file_identity(_tool(getattr(compiler, attribute), variable, choices))
    for attribute, variable, choices in (
      ("cc", "CC", ("clang", "gcc")),
      ("cxx", "CXX", ("clang++", "g++")),
      ("cmake", "CMAKE", ("cmake",)),
    )
  )
  # Include the compiler's actual standard-library search roots. No source is
  # compiled here. This catches toolchain headers being updated in-place.
  import shlex
  import subprocess

  environment = {**os.environ, **compiler.environment}
  # CMake initializes CMAKE_CXX_FLAGS from CXXFLAGS. Compiler drivers do not
  # consume that variable themselves: pass it explicitly when attesting the
  # actual headers/runtime (e.g. a private --gcc-toolchain or -stdlib choice).
  flags = (*shlex.split(environment.get("CXXFLAGS", "")), *compiler.cflags)
  command = [tools[1][0], *flags, "-E", "-x", "c++", "-v", "-"]
  search = subprocess.run(
    command, input="", text=True, capture_output=True, check=True, env=environment, cwd=compiler.definition_cwd
  ).stderr
  match = re.search(r"#include <\.\.\.> search starts here:\n(.*?)End of search list", search, re.DOTALL)
  user_roots = {str(root) for root in include_roots(compiler)}
  definition_cwd = compiler.definition_cwd
  system_roots = (
    tuple(
      (
        line.strip(),
        tree_identity(Path(line.strip()) if Path(line.strip()).is_absolute() else definition_cwd / line.strip()),
      )
      for line in match.group(1).splitlines()
      if str((Path(line.strip()) if Path(line.strip()).is_absolute() else definition_cwd / line.strip()).resolve())
      not in user_roots
    )
    if match
    else ()
  )
  system = tuple(records for _, records in system_roots)
  linked_runtime = []
  for name in ("libstdc++.so", "libgcc_s.so", "libc.so"):
    location = subprocess.run(
      [tools[1][0], *flags, f"-print-file-name={name}"],
      capture_output=True,
      text=True,
      check=True,
      env=environment,
      cwd=compiler.definition_cwd,
    ).stdout.strip()
    runtime_path = Path(location)
    if not runtime_path.is_absolute():
      runtime_path = compiler.definition_cwd / runtime_path
    if runtime_path.is_file():
      linked_runtime.append(file_identity(runtime_path))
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
      hardware,
      compiler.generator or os.environ.get("CMAKE_GENERATOR") or ("Ninja" if shutil.which("ninja") else None),
    )
  )
  generator = compiler.generator or os.environ.get("CMAKE_GENERATOR") or ("Ninja" if shutil.which("ninja") else None)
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
    "hardware_digest": digest(hardware),
    "generator": generator,
  }
  _write_build_input_trace(
    {"event": "compiler_identity", "identity": identity, "components": components}, compiler=compiler
  )
  if getattr(compiler, "_build_identity", None) != identity:
    compiler._native_compiler = None
    compiler._build_identity = identity
  _publish_compiler_attestation(attestation, identity, tools, components)
  return identity


def _read_attestation(path):
  try:
    return json.loads(path.read_text())
  except FileNotFoundError:
    return []


def _publish_compiler_attestation(attestation, identity, tools, components):
  from ._cache_lock import file_lock

  # Readers see a complete old or new record because writers use atomic replace.
  if any(record["identity"] == identity and "components" in record
         for record in _read_attestation(attestation)):
    return
  attestation.parent.mkdir(parents=True, exist_ok=True)
  with file_lock(attestation.with_suffix(".lock")):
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
