# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""One adapter registers independent Torch schemas and specialization orders."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
import vecops
import vecops.language as T


def _copy_factory(compiler):
  @T.jit(out_idx=-1, compiler=compiler)
  def factory():
    @T.template
    def copy(A: T.Tensor((4,), dtype=T.float32), C: T.Tensor((4,), dtype=T.float32)):
      for index in T.grid(4):
        T.store(C[index], T.load(A[index]))

    return copy

  return factory


def _fill_factory(compiler):
  @T.jit(out_idx=-1, compiler=compiler)
  def factory():
    @T.template
    def fill(A: T.Tensor((4,), dtype=T.float32), C: T.Tensor((4,), dtype=T.float32)):
      for index in T.grid(4):
        T.store(C[index], T.load(A[index]) + 1.0)
    return fill
  return factory


def test_torch_schema_keeps_specialization_order():
  from vecops import _schema_bridge

  symbolic = vecops.KernelDef("first::symbols", [vecops.TensorDef("A", ["M", "N"], dtype=vecops.float32)])._native()
  ordered = list(symbolic.values)
  reversed_schema = _schema_bridge._torch_schema("vecops_signature", symbolic, spec_order=tuple(reversed(ordered)))
  normal_schema = _schema_bridge._torch_schema("vecops_signature", symbolic, spec_order=tuple(ordered))
  assert normal_schema != reversed_schema


@pytest.mark.parametrize("nthreads", [2, 4])
def test_read_write_and_cache_only_share_artifact_and_dispatch_name(tmp_path, nthreads, torch_threads):
  torch = pytest.importorskip("torch")
  from dsl_test_utils import make_compiler
  from vecops import _schema_bridge

  rw = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "kernels", build_dir=tmp_path / "rw-build")
  torch_threads(nthreads)
  keys_before = set(_schema_bridge._registrations)
  first = _copy_factory(rw)()
  data = torch.arange(4, dtype=torch.float32)
  result = first(data)
  torch.testing.assert_close(result, data)
  with pytest.raises(RuntimeError):
    first(data.to(torch.int32))
  meta_input = torch.empty((4,), dtype=torch.float32, device="meta")
  meta_output = torch.empty_like(meta_input)
  assert first._core.torch()(meta_input, meta_output) is meta_output
  with pytest.raises((RuntimeError, ValueError), match="dtype"):
    first._core.torch()(meta_input.to(torch.int32), meta_output)
  with pytest.raises((RuntimeError, ValueError), match="dimension|shape"):
    first._core.torch()(meta_input[:3], meta_output)
  with pytest.raises((RuntimeError, ValueError), match="stride"):
    first._core.torch()(torch.empty_strided((4,), (2,), device="meta"), meta_output)
  co = vecops.Compiler(
    target="Native",
    cache_mode="cache-only",
    cache_dir=tmp_path / "kernels",
    build_dir=tmp_path / "co-build",
    cc=rw.cc,
    cxx=rw.cxx,
    jobs=2,
  )
  second = _copy_factory(co)()
  result2 = second(data)
  torch.testing.assert_close(result2, data)
  registrations = [
    r
    for key, r in _schema_bridge._registrations.items()
    if key not in keys_before and r.materialized and r.library == "vecops_language"
  ]
  first_registration, = registrations
  assert first._core.torch() is second._core.torch()
  # Both modes can dispatch concurrently through the same logical registration.
  with ThreadPoolExecutor(max_workers=2) as workers:
    concurrent = list(workers.map(lambda kernel: kernel(data), (first, second) * 8))
  for output in concurrent:
    torch.testing.assert_close(output, data)
  adapter = first_registration.adapter
  isolated = replace(first_registration, operator=second.operator.native,
                     library=f"vecops_isolated_bridge_test_{nthreads}", name="copy", ready=[False], torch_op=[None])
  adapter.materialize(isolated)
  isolated_output = torch.empty_like(data)
  getattr(torch.ops, isolated.library).copy.default(data, isolated_output)
  torch.testing.assert_close(isolated_output, data)

  # A different schema and arity still use the same binary and registration ABI.
  scalar_definition = vecops.KernelDef("mixed::scalar", [
      vecops.ValueDef("scalar", dtype=vecops.int64),
      vecops.TensorDef("C", [4], [1], dtype=vecops.float32, access=vecops.TensorAccess.output),
  ])._native()
  mixed = replace(isolated, name="mixed", kernel_def=scalar_definition,
                  ready=[False], torch_op=[None])
  adapter.materialize(mixed)
  assert mixed.adapter is adapter
  assert mixed.torch_op[0](7, meta_output) is None
  with pytest.raises(RuntimeError, match="different operator handle"):
    adapter.materialize(replace(first_registration, operator=isolated.operator))
  changed = vecops.KernelDef("different::schema", [
      vecops.TensorDef("A", [4], [1], dtype=vecops.float32),
      vecops.TensorDef("C", [4], [1], dtype=vecops.float32, access=vecops.TensorAccess.inout),
  ])._native()
  with pytest.raises(ValueError, match="schema or access changed"):
    _schema_bridge.register_torch_operator(first_registration.library, first_registration.name,
                                           first_registration.operator, changed, compiler=rw)
  for shape, stride, dtype in (([3], [1], vecops.float32), ([4], [2], vecops.float32),
                              ([4], [1], vecops.int32)):
    changed = vecops.KernelDef(first_registration.kernel_def.name, [
        vecops.TensorDef("A", shape, stride, dtype=dtype),
        vecops.TensorDef("C", [4], [1], dtype=vecops.float32, access=vecops.TensorAccess.output),
    ])._native()
    assert (_schema_bridge._torch_schema(first_registration.name, changed)
            == _schema_bridge._torch_schema(first_registration.name, first_registration.kernel_def))
    with pytest.raises(ValueError, match="schema or access changed"):
      _schema_bridge.register_torch_operator(first_registration.library, first_registration.name,
                                             first_registration.operator, changed, compiler=rw)
  replacement = _fill_factory(rw)()
  with pytest.raises(ValueError, match="implementation changed"):
    _schema_bridge.register_torch_operator(first_registration.library, first_registration.name,
                                           replacement.operator, first_registration.kernel_def, compiler=rw)


def test_bridge_failed_batch_removes_cpu_schemas_and_fake_implementations(tmp_path, monkeypatch):
  torch = pytest.importorskip("torch")
  from dsl_test_utils import make_compiler
  from vecops import _schema_bridge as bridge

  compiler = make_compiler(target="Native", jobs=2, cache_dir=tmp_path / "cache",
                           build_dir=tmp_path / "build")
  kernel = _copy_factory(compiler)()
  result = kernel(torch.arange(4, dtype=torch.float32))
  assert result.tolist() == [0., 1., 2., 3.]
  operator = kernel.operator.native
  definition = kernel.operator.kernel_def._native()
  namespace = "vecops_bridge_batch_rollback"
  batch = {name: bridge._make_registration(namespace, name, operator, definition, compiler, (), None)
           for name in ("good", "broken")}
  register_fake = torch.library.register_fake

  def fail_fake(qualified, *args, **kwargs):
    if qualified.endswith("::broken"):
      raise RuntimeError("requested Fake failure")
    return register_fake(qualified, *args, **kwargs)

  monkeypatch.setattr(torch.library, "register_fake", fail_fake)
  registrations = {(namespace, name): item for name, item in batch.items()}
  with pytest.raises(RuntimeError, match="requested Fake failure"):
    bridge.bind_manifest_registrations(registrations)
  assert all(not registration.materialized for registration in batch.values())
  assert all(not torch._C._dispatch_dump(f"{namespace}::{name}") for name in batch)
  assert all(key not in bridge._registrations for key in registrations)

  monkeypatch.setattr(torch.library, "register_fake", register_fake)
  bridge.bind_manifest_registrations(registrations)
  for registration in batch.values():
    output = torch.empty_like(result)
    registration.wrapper(result, output)
    torch.testing.assert_close(output, result)


def test_cache_only_bridge_reuses_rw_artifact_in_a_fresh_process(tmp_path):
  from vecops._compiler import _sdk

  # The test's checkout is not necessarily the selected distribution. In an
  # editable install the extension is elsewhere; in a wheel even the Python
  # package is elsewhere. Preserve and verify the parent's actual selection.
  root = Path(__file__).resolve().parents[2]
  sdk, layout = _sdk()
  bridge_cache = tmp_path / "bridges"
  env = os.environ.copy()
  env["VECOPS_BRIDGE_TEST_ROOT"] = str(root)
  env["VECOPS_BRIDGE_TEST_DISTRIBUTION"] = json.dumps(
    {
      "package": str(Path(vecops.__file__).resolve()),
      "extension": str(Path(vecops._C.__file__).resolve()),
      "sdk": str(sdk.resolve()),
      "sdk_layout": str(layout),
    }
  )
  env["VECOPS_BRIDGE_CACHE"] = str(tmp_path / "kernels")
  env["VECOPS_CACHE_DIR"] = str(bridge_cache)
  names = []
  for mode in ("read-write", "cache-only", "read-write"):
    env["VECOPS_BRIDGE_MODE"] = mode
    env["VECOPS_BRIDGE_BUILD"] = str(tmp_path / f"{mode}-build")
    before = (
      sorted(
        (path.relative_to(bridge_cache), path.stat().st_size, path.stat().st_mtime_ns)
        for path in bridge_cache.rglob("*")
        if path.is_file()
      )
      if bridge_cache.exists()
      else []
    )
    process = subprocess.run(
      [sys.executable, str(Path(__file__).with_name("bridge_dynamic_registration_child.py"))],
      cwd=root,
      env=env,
      capture_output=True,
      text=True,
      check=False,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    names.append(process.stdout.strip().splitlines()[-1])
    if mode == "cache-only":
      after = sorted(
        (path.relative_to(bridge_cache), path.stat().st_size, path.stat().st_mtime_ns)
        for path in bridge_cache.rglob("*")
        if path.is_file()
      )
      assert after == before
      assert not (tmp_path / "cache-only-build").exists()
  # The read-write caller after cache-only must reuse the same artifact without
  # replacing the cache-only registration or compiling a mode-specific DSO.
  assert names[0] == names[1] == names[2]
  assert len(list(bridge_cache.rglob("libvecops_torch_rt.so"))) == 1
