# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Scalar short circuit, static diagnostics and integer disjunction facts."""

import numpy as np
import pytest
import vecops.language as T
from dsl_test_utils import make_compiler
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.facts import IntegerFacts, ValueFacts
from vecops.language._compiler.backends.cpu.backend import CPUBackend
from vecops.language._compiler.frontend.diagnostics import DSLError
from vecops.language._compiler.frontend.parser import lower
from vecops.language._debug.interpreter import Interpreter


def execute_reference(kernel, **arguments):
  ir = lower(kernel.ir)
  Interpreter(ir, arguments).block(ir.body)


def test_static_assert_has_scalar_short_circuit_and_preserves_messages():
  @T.template
  def unused_rhs(n: int):
    T.static_assert(True or n.invalid_attribute)
    T.static_assert(not (False and n.invalid_attribute))

  assert not lower(unused_rhs.ir).body.statements

  message = "fixed shape was required"

  @T.template
  def invalid():
    T.static_assert(False, message)

  with pytest.raises(DSLError, match=message):
    lower(invalid.ir)


def test_static_assert_diagnoses_malformed_calls():
  @T.template
  def missing():
    T.static_assert()

  @T.template
  def extra():
    T.static_assert(True, "one message", "extra")

  @T.template
  def scalar_number():
    T.static_assert(1)

  @T.template
  def scalar_string():
    T.static_assert("yes")

  @T.template
  def message_type():
    T.static_assert(True, 1)

  @T.template
  def dynamic(n: int):
    T.static_assert(n > 0)

  for kernel, diagnostic in [
    (missing, "expects a condition"),
    (extra, "expects a condition"),
    (scalar_number, "must be a scalar boolean"),
    (scalar_string, "must be a scalar boolean"),
    (message_type, "message must be a compile-time string"),
    (dynamic, "condition is not proven true"),
  ]:
    with pytest.raises(DSLError, match=diagnostic):
      lower(kernel.ir)


@T.func(inline=False)
def checked(n):
  assert n > 0, "called with a nonpositive value"
  return n == 7


@T.func(inline=False)
def advance(counter):
  count = T.load(counter[0]) + 1
  T.store(counter[0], count)
  return count < 4


@T.template
def short_circuit(R: T.Tensor((4,), dtype=T.int64, access="output"), *, n: int):
  assert n == 0 or checked(n)
  assert not (n != 0 and not checked(n))
  choice = 7 if n == 0 else int(checked(n)) + 6
  T.store(R[0], choice)
  counter = R[1:2]
  T.store(counter[0], 0)
  count = 0
  while count < 5 and advance(counter):
    count += 1
  T.store(R[2], count)
  T.store(R[3], int(T.load(counter[0]) == 4))


@pytest.mark.parametrize("n", [0, 7])
def test_statementful_scalar_conditions_execute_only_on_selected_paths(n):
  out = np.empty(4, dtype=np.int64)
  execute_reference(short_circuit, R=out, n=n)
  np.testing.assert_array_equal(out, [7, 4, 3, 1])


def test_statementful_conditions_execute_natively(tmp_path):
  compiler = make_compiler(target="AVX512", jobs=2, build_dir=tmp_path / "build", cache_dir=tmp_path / "cache")
  kernel = T.compile(short_circuit, compiler=compiler)
  for n in (0, 7):
    out = np.empty(4, dtype=np.int64)
    kernel(out, n=n)
    np.testing.assert_array_equal(out, [7, 4, 3, 1])


def test_reference_short_circuits_scalar_memory_operands():
  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.int64), *, i: int):
    assert i >= A.shape[0] or T.load(A[i]) >= 0
    assert not (i < A.shape[0] and T.load(A[i]) < 0)
    assert (1 if i >= A.shape[0] else T.load(A[i])) >= 0

  for i in (0, 1, 3):
    execute_reference(kernel, A=np.array([4], dtype=np.int64), i=i)


def test_forwarded_writes_precede_a_skipped_private_call():
  @T.func(inline=False)
  def inspect_row(row):
    return T.reduce_add(T.load(row)) == 28

  @T.template
  def kernel(R: T.Tensor((4,), dtype=T.int64, access="output"), *, skip: bool):
    scratch = T.alloc((4,), T.int64)
    T.store(scratch, T.full((4,), 7, dtype=T.int64))
    assert skip or inspect_row(scratch)
    T.copy(scratch, R)

  for skip in (False, True):
    out = np.empty(4, dtype=np.int64)
    execute_reference(kernel, R=out, skip=skip)
    np.testing.assert_array_equal(out, [7] * 4)


def test_integer_disjunction_infers_only_common_ranges_and_residues():
  m = I.Expr(I.ScalarType(T.int64), "raw", data="m")
  n = I.Expr(m.type, "raw", data="n")
  facts = ValueFacts({("raw", "m"): IntegerFacts(0, 128), ("raw", "n"): IntegerFacts(0, 128)})
  first, second = (I.binary("eq", m, I.literal(v)) for v in (8, 16))
  assert facts.refinement(I.binary("or", first, second)) == {("raw", "m"): IntegerFacts(8, 16, 8)}
  different_key = I.binary("eq", n, I.literal(16))
  assert not facts.refinement(I.binary("or", first, different_key))

  @T.template
  def kernel(A: T.Tensor((T.dynamic(lower=0, upper=128),), dtype=T.float32)):
    n = A.shape[0]
    assert n == 8 or n == 16, "validate supported extents"
    assert 8 <= n <= 16 and n % 8 == 0, "implied by supported extents"

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  assert "validate supported extents" in source
  assert "implied by supported extents" not in source


def test_asserted_float_facts_follow_the_exact_scalar_version():
  @T.template
  def kernel(X: T.Tensor((2,), dtype=T.float32), Y: T.Tensor((3,), dtype=T.float32, access="output")):
    x = T.load(X[0])
    assert x <= 0 or T.isnan(x)
    T.store(Y[0], T.exp(x))
    x = T.load(X[1])
    T.store(Y[1], T.exp(x))
    if x <= 0:
      T.store(Y[2], T.exp(x))
    else:
      T.store(Y[2], T.exp(x))

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  callsites = [line for line in source.splitlines() if "vecops::vec::exp(" in line]
  assert len(callsites) == 4
  assert "vecops::vec::fp::nonpositive_or_nan" in callsites[0]
  assert "vecops::vec::opt::assume" not in callsites[1]
  assert "vecops::vec::fp::interval<" in callsites[2]
  assert "vecops::vec::fp::or_nan" in callsites[3]


def test_assumed_scalar_survives_assignment_and_reaches_both_consumers():
  @T.template
  def kernel(X: T.Tensor((), dtype=T.float32), Y: T.Tensor((2,), dtype=T.float32, access="output")):
    x = T.assume(T.load(X), T.fp.interval(-2, 0))
    T.store(Y[0], T.exp(x))
    T.store(Y[1], T.exp2(x))

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  callsites = [line for line in source.splitlines() if "vecops::vec::exp(" in line or "vecops::vec::exp2(" in line]
  assert len(callsites) == 2
  assert all("vecops::vec::fp::interval<" in line for line in callsites)


def test_chained_comparison_captures_the_middle_value_before_the_next_operand():
  @T.func(inline=False)
  def limit(counter):
    T.store(counter[0], 99)
    return 5

  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.int64, access="inout"), R: T.Tensor((1,), dtype=T.bool_, access="output")):
    T.store(R[0], 0 <= T.load(A[0]) < limit(A) < 10)

  for initial, expected, final in [(-1, False, -1), (1, True, 99)]:
    counter = np.array([initial], dtype=np.int64)
    out = np.empty(1, dtype=np.bool_)
    execute_reference(kernel, A=counter, R=out)
    assert bool(out[0]) == expected
    assert int(counter[0]) == final

  @T.template
  def single(A: T.Tensor((1,), dtype=T.int64, access="inout")):
    assert T.load(A[0]) < limit(A)

  counter = np.array([1], dtype=np.int64)
  execute_reference(single, A=counter)
  assert int(counter[0]) == 99


def test_tile_logical_rhs_remains_eager():
  @T.func(inline=False)
  def mask(S, A):
    T.store(S[0], 7)
    return T.load(A) > 0

  @T.template
  def kernel(A: T.Tensor((4,), dtype=T.int64), S: T.Tensor((1,), dtype=T.int64, access="output"),
             Y: T.Tensor((4,), dtype=T.bool_, access="output"), *, enabled: bool):
    T.store(Y, enabled and mask(S, A))

  counter = np.zeros(1, dtype=np.int64)
  out = np.ones(4, dtype=np.bool_)
  execute_reference(kernel, A=np.arange(4, dtype=np.int64), S=counter, Y=out, enabled=False)
  assert int(counter[0]) == 7
  assert not np.any(out)


def test_float_classification_guards_only_supply_the_facts_they_prove():
  @T.template
  def kernel(X: T.Tensor((2,), dtype=T.float32), Y: T.Tensor((3,), dtype=T.float32, access="output")):
    x = T.load(X[0])
    assert not T.isnan(x)
    T.store(Y[0], T.exp(x))
    assert T.isfinite(x)
    T.store(Y[1], T.exp2(x))
    z = T.load(X[1])
    if T.isfinite(z) or T.isnan(z):
      T.store(Y[2], T.exp10(z))
    else:
      T.store(Y[2], 0)

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  calls = [line for line in source.splitlines() if any(f"vecops::vec::{name}(" in line for name in ("exp", "exp2", "exp10"))]
  assert len(calls) == 3
  assert "vecops::vec::fp::no_nan" in calls[0]
  assert "vecops::vec::fp::finite" in calls[1]
  assert "vecops::vec::opt::assume" not in calls[2]


def test_float_assertion_disjunction_keeps_common_open_bounds():
  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.float32), B: T.Tensor((1,), dtype=T.float32, access="output")):
    x = T.load(A[0])
    assert (0.25 < x < 0.5) or (0.5 < x <= 0.75)
    B[0] = T.exp(x)

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  calls = [line for line in source.splitlines() if "vecops::vec::exp(" in line]
  assert len(calls) == 1
  assert "0x1.0000000000000p-2" in calls[0]
  assert "0x1.8000000000000p-1" in calls[0]
  assert "vecops::vec::fp::Endpoints::LeftOpen" in calls[0]


def test_guard_facts_combine_with_explicit_facts_for_paired_math():
  @T.template
  def kernel(A: T.Tensor((1,), dtype=T.float32), C: T.Tensor((2,), dtype=T.float32, access="output")):
    x = T.load(A[0])
    assert -0.25 <= x <= 0.25
    s, c = T.sincospi(x, assume=T.fp.finite)
    C[0] = s
    C[1] = c

  source = CPUBackend().lower(kernel.ir, (), target="AVX512").source
  calls = [line for line in source.splitlines() if "vecops::vec::sincospi(" in line]
  assert len(calls) == 1
  assert "vecops::vec::fp::finite" in calls[0]
  assert "-0x1.0000000000000p-2" in calls[0]
  assert "0x1.0000000000000p-2" in calls[0]
