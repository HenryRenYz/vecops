# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Run the same metadata obligations in SME and AMX instruction regions."""

import os

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import amx_tile_available_for_test, matrix_test_target
from vecops._arm_vector_state import VectorState, get_vector_state
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.constraints import local_references
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.backends.cpu.hardware import ExactHardwareCheck, preflight
from vecops.language._compiler.ir.traversal import nodes


@T.func
def _empty(A, cap):
  for i in T.serial(4):
    for j in T.serial(i, T.min(i, cap)):
      T.prefetch(A[16 + j])


@T.func
def _unproved_activity(A, cap):
  for i in T.serial(3):
    for j in T.serial(i, i + i * (i - 1) * cap):
      T.prefetch(A[16 + j])


@T.func
def _div_with_parameter(A, cap):
  for i in T.serial(4):
    for j in T.serial(8 - 2 * i):
      T.prefetch(A[i + (j + cap) // 2])


@T.func
def _div_correlated(A, cap):
  for i in T.serial(4):
    for j in T.serial(8 - 2 * i):
      T.prefetch(A[(2 * i + j) // 2 + 1])


@T.func
def _true_oob(A, cap):
  for i in T.serial(16):
    T.prefetch(A[i + 1])


@T.func
def _slice_index(A, pos):
  T.prefetch(A[2:4][pos])


_ACCESS_CASES = [
  (_empty, (3, 4, 5, 9, 16), ()),
  (_unproved_activity, (0,), (1,)),
  (_div_with_parameter, (0, 3, 16), (-1, 32)),
  (_div_correlated, (0,), ()),
  (_true_oob, (), (0,)),
  (_slice_index, (0, 1), (-1, 2, 5)),
]


def _access_kernel(body, kind):
  if kind == "sme":
    @T.template
    def kernel(A: T.Tensor((16,), dtype=T.float32), cap: T.int64):
      with T.sme.region():
        body(A, cap)
  else:
    @T.template
    def kernel(A: T.Tensor((16,), dtype=T.float32), cap: T.int64):
      with T.amx.region(((1, 4),)):
        body(A, cap)
  return kernel


def _strided_kernel(n, step):
  count = (n + step - 1) // step

  @T.template
  def kernel(A: T.Tensor((n,), dtype=T.float32), O: T.Tensor((count,), dtype=T.float32, access="output")):
    with T.sme.region():
      value = T.sme.load(A[:n:step], strided=True)
      T.sme.store(value, O)

  return kernel


def _plan(kernel, kind):
  target = matrix_test_target("SME" if kind == "sme" else "AVX512")
  options = {"_vector_state": VectorState(64, 64)} if kind == "sme" else {}
  artifact = CPUBackend().lower(kernel.ir, (), target=target, options=options)
  plan, = artifact.backend_ir.hardware.values()
  return plan


def _lexical_fallback(block, declared=frozenset()):
  if block is None:
    return
  for statement in block.statements:
    if isinstance(statement, I.For):
      assert local_references((statement.start, statement.stop, statement.step)) <= declared
      _lexical_fallback(statement.body, declared | {statement.target})
    elif isinstance(statement, I.If):
      assert local_references(statement.condition) <= declared
      _lexical_fallback(statement.body, declared)
      _lexical_fallback(statement.otherwise, declared)
    elif isinstance(statement, ExactHardwareCheck):
      assert local_references(statement.condition) <= declared


@pytest.mark.parametrize("kind", ("amx", "sme"))
@pytest.mark.parametrize("body,accepted,rejected", _ACCESS_CASES)
def test_relational_hardware_structure(kind, body, accepted, rejected):
  plan = _plan(_access_kernel(body, kind), kind)
  assert not local_references(plan.checks)
  _lexical_fallback(plan.fallback)
  if body in (_empty, _div_correlated):
    assert not plan.checks
  if body is _slice_index:
    assert len(plan.checks) == 1 and plan.fallback is None
  if body is _unproved_activity:
    assert plan.fallback is not None


def test_hardware_preflight_requires_dominating_declaration():
  missing = I.Expr(I.ScalarType(T.bool_), "local", data="not_yet_declared")
  region = I.HardwareRegion("sme", I.Block([I.Assert(missing, "metadata predicate")]))
  with pytest.raises(TypeError, match="hardware preflight references unavailable metadata: not_yet_declared"):
    preflight(region, available=())


def _preflight_report(case, source):
  preflight = source.split("/* hardware preflight */", 1)[1].split("/* end hardware preflight */", 1)[0]
  print(f"{case} checks={preflight.count('throw std::invalid_argument')} fallback_loops={preflight.count('for (vecops::nint_t')}")


@pytest.mark.parametrize("body,accepted,rejected", _ACCESS_CASES)
def test_relational_hardware_native(body, accepted, rejected, compiler):
  kind = "sme" if os.uname().machine == "aarch64" else "amx"
  if kind == "sme" and get_vector_state().sme_bytes is None:
    pytest.skip("actual SME target required")
  if kind == "amx" and not amx_tile_available_for_test():
    pytest.skip("actual AMX tile target required")
  kernel = _access_kernel(body, kind)
  compiled = T.compile(kernel, compiler=compiler)
  A = np.arange(16, dtype=np.float32)
  for value in accepted:
    compiled(A, value)
  for value in rejected:
    with pytest.raises(RuntimeError, match="hardware view index is outside its tensor"):
      compiled(A, value)
  _preflight_report(body.__name__, compiled.generated_source)


@pytest.mark.parametrize("n,step,accepted", [(16, 1, True), (31, 2, True), (32, 2, True), (33, 2, False)])
def test_sme_strided_word_structure(n, step, accepted):
  plan = _plan(_strided_kernel(n, step), "sme")
  assert not local_references(plan.checks)
  assert plan.fallback is None
  assert len(plan.checks) == (0 if accepted else 1)


@pytest.mark.parametrize("n,step,accepted", [(16, 1, True), (31, 2, True), (32, 2, True), (33, 2, False)])
def test_sme_strided_word_native(n, step, accepted, compiler):
  if get_vector_state().sme_bytes != 64:
    pytest.skip("actual 64-byte SME streaming vector required")
  kernel = _strided_kernel(n, step)
  compiled = T.compile(kernel, compiler=compiler)
  A = np.arange(n, dtype=np.float32)
  O = np.full((n + step - 1) // step, np.nan, dtype=np.float32)
  if accepted:
    compiled(A, O)
    np.testing.assert_array_equal(O, A[::step])
  else:
    with pytest.raises(RuntimeError, match="SME operand must fit one streaming word/tile"):
      compiled(A, O)
    assert np.isnan(O).all()
  _preflight_report(f"strided_n{n}_step{step}", compiled.generated_source)
