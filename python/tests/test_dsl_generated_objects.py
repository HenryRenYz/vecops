# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""The two native units have independent inputs but one published module."""

from pathlib import Path

import numpy as np
import pytest
import vecops
import vecops.language as T


def test_generated_objects_are_validated_independently(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  monkeypatch.setattr("vecops._installation.installed_preparation", lambda *args: None)
  monkeypatch.setattr("vecops._installation._directory", lambda: tmp_path / "isolated-sdk")
  for key in ("CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CPATH", "CXXFLAGS", "CPPFLAGS",
              "GCC_EXEC_PREFIX", "COMPILER_PATH", "CMAKE_TOOLCHAIN_FILE"):
    monkeypatch.delenv(key, raising=False)

  def build(bias, *, rename=False, size=128, jobs=2, flags=(), pch="always"):
    @T.template
    def first(x: T.Tensor((size,), dtype=T.float32), y: T.Tensor((size,), dtype=T.float32, access="output")):
      T.store(y[:], T.load(x[:]) + bias)

    @T.template
    def second(x: T.Tensor((size,), dtype=T.float32), y: T.Tensor((size,), dtype=T.float32, access="output")):
      T.store(y[:], T.load(x[:]) + bias)

    compiler = vecops.Compiler(pch=pch, jobs=jobs, cflags=flags)
    op = T.compile(second if rename else first, out_idx=[1], compiler=compiler)
    x = np.arange(size, dtype=np.float32)
    np.testing.assert_array_equal(op(x), x + bias)
    log = next(event["log_path"] for event in reversed(op.get_build_report())
               if event["phase"].startswith("kernels: build"))
    return (Path(log).parent / "build.ninja").read_text()

  graph = build(1.0)
  assert "vecops_compute.cpp" in graph and "# Restored" not in graph
  records = list(tmp_path.glob("kernel-toolchains-v1/objects-v1/*/record"))
  compiler_ids = {path.read_text() for path in tmp_path.glob("kernel-toolchains-v1/*/CXX.id")}
  assert compiler_ids
  if not compiler_ids.intersection({"GNU", "Clang"}):
    assert not records
    pytest.skip("compiler does not support the attested object cache")
  assert len(records) == 2
  assert "# Restored vecops_adapter.cpp" in build(2.0)
  assert "# Restored vecops_compute.cpp" in build(2.0, rename=True)
  adapter, = [p for p in records if b"int32_t prepare_plan" in p.read_bytes()]
  adapter.write_bytes(adapter.read_bytes()[:-1])
  assert "# Restored" not in build(3.0)
  assert "# Restored vecops_adapter.cpp" in build(4.0)
  assert "# Restored" not in build(4.0, size=256)
  assert "vecops_compute.cpp" not in build(5.0, jobs=1)
  assert "vecops_compute.cpp" not in build(6.0, flags=("-DVECOPS_CACHE_TEST=1",))
  assert "# Restored" not in build(7.0, pch="never")
  assert "# Restored vecops_adapter.cpp" in build(8.0, pch="never")


def test_generated_scalar_binding_with_dynamic_extent(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  length = T.dynamic(lower=1)

  @T.template
  def scaled(x: T.Tensor((length,), dtype=T.float32), scale: T.float32,
             y: T.Tensor((length,), dtype=T.float32, access="output")):
    T.store(y[:], T.load(x[:]) * scale)

  op = T.compile(scaled, compiler=vecops.Compiler(jobs=2, pch="always"))
  for size, scale in ((17, 2.0), (129, -0.5), (17, 0.25)):
    x = np.arange(size, dtype=np.float32)
    out = np.empty_like(x)
    op(x, scale, out)
    np.testing.assert_array_equal(out, x * scale)


def test_constant_used_only_to_select_full_blocks_is_not_an_object_dependency(tmp_path, monkeypatch):
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  compiler = vecops.Compiler(jobs=2, pch="always")

  def build(extent):
    Length = T.Const(extent)

    @T.template
    def full_blocks(x: T.Tensor((128,), dtype=T.float32), y: T.Tensor((128,), dtype=T.float32, access="output")):
      for i in T.grid(Length // 64):
        T.store(y[i * 64:i * 64 + 64], T.load(x[i * 64:i * 64 + 64]) + 1.0)

    op = T.compile(full_blocks, compiler=compiler)
    x = np.arange(128, dtype=np.float32)
    y = np.zeros_like(x)
    op(x, y)
    n = extent // 64 * 64
    np.testing.assert_array_equal(y[:n], x[:n] + 1)
    np.testing.assert_array_equal(y[n:], 0)
    log = next(event["log_path"] for event in reversed(op.get_build_report())
               if event["phase"].startswith("kernels: build"))
    directory = Path(log).parent
    inputs = directory.parent / "tasks/0/input"
    return ((directory / "build.ninja").read_text(), (inputs / "vecops_spec.h").read_text(),
            (inputs / "vecops_compute.cpp").read_text())

  graph, spec, source = build(128)
  if not list(tmp_path.glob("kernel-toolchains-v1/objects-v1/*/record")):
    pytest.skip("toolchain does not support object restoration")
  assert "# Restored" not in graph and "VECOPS_DSL_STANDALONE_COMPUTE" in source
  assert '#include "vecops_spec.h"' not in source
  assert "using VecopsTensorArg0 = ::vecops::tensor::Tensor<" in source
  assert "template void __vecops_dsl_resident_lane__<" in source
  assert "void __kernel__(" not in source and "make_tensor(" not in source
  assert "vecops-adapter-only" not in source
  graph, new_spec, new_source = build(129)
  assert spec != new_spec and new_source == source
  assert "# Restored vecops_compute.cpp" in graph and "# Restored vecops_adapter.cpp" not in graph
  graph, _, changed = build(127)
  assert source != changed and "# Restored vecops_compute.cpp" not in graph


def test_data_only_compute_reuse_across_outer_extents(tmp_path, monkeypatch):
  import platform

  if platform.machine().lower() not in {"x86_64", "amd64"}:
    pytest.skip("x86 data-only ABI")
  monkeypatch.setenv("VECOPS_CACHE_DIR", str(tmp_path))
  for key in ("CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CPATH", "CXXFLAGS", "CPPFLAGS",
              "GCC_EXEC_PREFIX", "COMPILER_PATH", "CMAKE_TOOLCHAIN_FILE"):
    monkeypatch.delenv(key, raising=False)

  def build(rows, span):
    @T.template
    def panel(x: T.Tensor((rows, span), dtype=T.float32),
              y: T.Tensor((span, span), dtype=T.float32, access="output")):
      T.library.transpose_copy(x[:span, :], y[:, :])

    op = T.compile(panel, compiler=vecops.Compiler(jobs=4, pch="always"))
    x = np.arange(rows * span, dtype=np.float32).reshape(rows, span)
    y = np.empty((span, span), dtype=np.float32)
    op(x, y)
    np.testing.assert_array_equal(y, x[:span].T)
    log = next(event["log_path"] for event in reversed(op.get_build_report())
               if event["phase"].startswith("kernels: build"))
    directory = Path(log).parent
    source = directory.parent / "tasks/0/input/vecops_compute.cpp"
    return source.read_text(), (directory / "build.ninja").read_text()

  first, graph = build(160, 128)
  assert "DataArgument" in first and "# Restored" not in graph
  if not list(tmp_path.glob("kernel-toolchains-v1/objects-v1/*/record")):
    pytest.skip("object reuse disabled for this toolchain")
  second, graph = build(192, 128)
  assert first == second and "# Restored vecops_compute.cpp" in graph
  assert "# Restored vecops_adapter.cpp" not in graph
  changed, graph = build(192, 64)
  assert changed != first and "# Restored vecops_compute.cpp" not in graph
