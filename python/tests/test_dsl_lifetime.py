# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Lifetimes of shared source, analysis and generated program artifacts."""

import os
from dataclasses import replace
from pathlib import Path

import vecops.language as T
from dsl_test_utils import matrix_test_target
from vecops import _identity
from vecops._compiler import sdk_observation
from vecops.language._compiler import ir as I
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.environment import freeze, registry_fingerprint
from vecops.language._compiler.operations import snapshot
from vecops.language._compiler.operations.builtin import builtin_integer_arithmetic
from vecops.language._compiler.passes.kernel.canonicalize import expression_cse
from vecops.language._compiler.passes.kernel.uses import UseIndex
from vecops.language._compiler.passes.manager import PassContext
from vecops.language._compiler.pipeline import load_builtin_passes


def test_registry_reuses_exact_package_files_within_lookup(monkeypatch):
  load_builtin_passes()
  expected = registry_fingerprint()
  read = _identity.file_identity
  seen = []

  def observe(path, *args, **kwargs):
    seen.append(Path(path))
    return read(path, *args, **kwargs)

  monkeypatch.setattr(_identity, "file_identity", observe)
  with sdk_observation():
    _identity.implementation_identity()
    seen.clear()
    assert registry_fingerprint() == expected
    assert not any(p.is_relative_to(Path(_identity.__file__).parent) and p.suffix == ".py" for p in seen)


def test_callable_inventory_expires_on_next_observation(tmp_path, monkeypatch):
  path = tmp_path / "plugin.py"
  path.write_text("v = 1")
  previous = path.stat()
  old = _identity.file_identity(path)
  monkeypatch.setattr(_identity.inspect, "getsourcefile", lambda _: str(path))
  with sdk_observation() as observed:
    observed["python", Path(_identity.__file__).parent] = (old,)
    assert _identity._callable_source_identity(freeze) == old
  path.write_text("v = 2")
  os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
  with sdk_observation():
    new = _identity._callable_source_identity(freeze)
    assert new != old and new == _identity.file_identity(path)


def test_expression_numbers_survive_reordering_but_representatives_do_not():
  uses = UseIndex()
  context = PassContext("kernel", {"_compiler_environment": freeze()}, uses=uses)
  leaf = I.literal(1)
  first = I.Expr(leaf.type, "add", (leaf, leaf))
  second = replace(first)
  ir = I.KernelIR(I.Block(), {}, {})
  for a, b in ((first, second), (second, first)):
    ir.body.statements = [I.Assign("a", a), I.Assign("b", b)]
    result = expression_cse(ir, context)
    assert result.ir.body.statements[1].value is a
    assert uses.expression_keys[a] == uses.expression_keys[b]
  assert not uses.immutable(replace(first, data=[leaf]))


def test_coordinate_proofs_require_the_builtin_extrema_guard():
  catalog = snapshot()
  assert builtin_integer_arithmetic(catalog)
  for name in ("min", "max", "add", "sub", "mul"):
    definition = replace(catalog.get(name), fold_guard=lambda _: True)
    assert not builtin_integer_arithmetic(replace(catalog, definitions={**catalog.definitions, name: definition}))


def test_large_grid_compute_unit_excludes_outer_bounds_only_when_proved():
  def source(m, n, k):
    @T.template
    def mm(a: T.Tensor((m, k), dtype=T.bfloat16), b: T.Tensor((k, n), dtype=T.bfloat16),
           c: T.Tensor((m, n), dtype=T.bfloat16, access="output")):
      for i, j in T.grid(m // 128, n // 128):
        x = i * 128
        y = j * 128
        T.store(c[x:x + 128, y:y + 128], T.dot(a[x:x + 128, :], b[:, y:y + 128], acc_dtype=T.float32))

    return CPUBackend().lower(mm.ir, (2,), target=matrix_test_target("AVX512")).source

  marker = "// vecops-adapter-only-v1\n// vecops-grid-program-v1"
  first, adapter = source(256, 512, 1023).split(marker)
  second, other = source(384, 512, 1023).split(marker)
  assert first == second and adapter != other
  assert source(384, 512, 1025).split(marker)[0] != first
  assert marker not in source(256, 256, 256)
