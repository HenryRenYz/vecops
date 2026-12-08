# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Attest the instruction capabilities of the generated-kernel toolchain."""

from dataclasses import replace
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
from tempfile import TemporaryDirectory

from ..... import _C
from ....._cache_lock import file_lock
from ....._compiler import _sdk, _tool
from ....._identity import digest
from .cost import resolve_target


FEATURES = (
  "HAS_AMX_TILE", "HAS_AMX_BF16", "HAS_AMX_FP16", "HAS_AMX_INT8",
  "HAS_SME", "HAS_SME_FA64", "HAS_SME_F64F64", "HAS_SME_I16I64", "HAS_SME2",
)

_TARGET_PROBE_TIMEOUT = 1800


def _run_probe_command(command, environment, cwd):
  # CMake can launch a compiler and Ninja in its try-compile directory.
  # Stop the whole probe before TemporaryDirectory removes that directory.
  with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                        env=environment, cwd=cwd, start_new_session=True) as process:
    try:
      stdout, stderr = process.communicate(timeout=_TARGET_PROBE_TIMEOUT)
    except BaseException:
      try:
        os.killpg(process.pid, signal.SIGKILL)
      except ProcessLookupError:
        pass
      process.wait()
      raise
    if process.returncode:
      raise RuntimeError(f"DSL target capability probe failed:\n{stdout}{stderr}")
    return stdout


def compiler_target(compiler, build_identity):
  """Read the same target macros as a generated kernel, once per build policy."""
  target = resolve_target(compiler.target)
  if target.architecture not in {"x86", "arm"}:
    return target
  key = digest(("dsl-matrix-capabilities-v1", build_identity))
  path = compiler.cache_dir / "target-capabilities" / f"{key}.json"
  if compiler.cache_mode == _C.ArtifactCacheMode.cache_only or _C._artifact_read_only():
    if not path.is_file():
      raise ImportError("cache-only DSL execution has no matching target capability attestation")
    return replace(target, matrix_features=tuple(json.loads(path.read_text())))
  path.parent.mkdir(parents=True, exist_ok=True)
  with file_lock(path.with_suffix(".lock")):
    if path.is_file():
      features = json.loads(path.read_text())
    else:
      with TemporaryDirectory(prefix="probe-", dir=path.parent) as temporary:
        features = _probe(compiler, Path(temporary))
        pending = Path(temporary) / "features.json"
        pending.write_text(json.dumps(features))
        pending.replace(path)
  return replace(target, matrix_features=tuple(features))


def _probe(compiler, directory):
  sdk, layout = _sdk()
  cfg = sdk / "lib/cmake/Vecops"
  include = sdk / "include"
  target, options, definitions = compiler._kernel_target_options()

  def quote(value):
    # CMake bracket arguments preserve compiler options verbatim.
    value = str(value)
    marks = "="
    while f"]{marks}]" in value:
      marks += "="
    return f"[{marks}[{value}]{marks}]"

  if layout == _C.SdkLayout.package:
    setup = f"find_package(Vecops CONFIG REQUIRED PATHS {quote(cfg)} NO_DEFAULT_PATH)\n"
  else:
    cfg = sdk / "cmake"
    setup = f"include({quote(cfg / 'VecopsNativeArch.cmake')})\n"
  (directory / "CMakeLists.txt").write_text(
    "cmake_minimum_required(VERSION 3.22)\nproject(VecopsTargetProbe LANGUAGES C CXX)\n"
    + setup
    + f"include({quote(cfg / 'VecopsTargetArch.cmake')})\n"
    + "add_library(probe OBJECT probe.cpp)\n"
    + f"vecops_configure_target_arch(TARGET probe ARCH {quote(target)})\n"
    + f"target_include_directories(probe PRIVATE {quote(include)})\n"
    + f"target_compile_options(probe PRIVATE {' '.join(map(quote, options))})\n"
    + f"target_compile_definitions(probe PRIVATE {' '.join(map(quote, definitions))})\n"
  )
  (directory / "probe.cpp").write_text(
    "#include <vecops/platform/Features.h>\n"
    "#if defined(HAS_FIXED_SVE_BITS) && (!defined(HAS_FIXED_STREAMING_SVE_BITS) || FIXED_SVE_BITS != FIXED_STREAMING_SVE_BITS)\n"
    "#undef HAS_SME_FA64\n#endif\n"
  )
  cc = _tool(compiler.cc, "CC", ("clang", "gcc"))
  cxx = _tool(compiler.cxx, "CXX", ("clang++", "g++"))
  cmake = _tool(compiler.cmake, "CMAKE", ("cmake",))
  environment = {**os.environ, **compiler.environment}
  configure = [
    str(cmake), "-S", str(directory), "-B", str(directory / "build"),
    "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
  ]
  if generator := compiler._cmake_generator():
    configure.extend(("-G", generator))

  _run_probe_command(configure, environment, compiler.definition_cwd)
  entry, = json.loads((directory / "build/compile_commands.json").read_text())
  command = shlex.split(entry["command"])
  index = command.index("-o")
  del command[index:index + 2]
  command.remove("-c")
  macros = _run_probe_command([*command, "-dM", "-E"], environment, entry["directory"])
  defined = {line.split()[1] for line in macros.splitlines() if line.startswith("#define ")}
  return sorted(defined.intersection(FEATURES))
