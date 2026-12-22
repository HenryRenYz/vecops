# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Program-point facts preserve loop semantics, traps and historical reads."""

from dataclasses import dataclass, replace

import pytest
import vecops.language as T
from dsl_test_utils import compute_body
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis.facts import (
  IntegerFacts,
  ScalarAliases,
  ValueFacts,
  abi_metadata_constants,
  induction_facts,
)
from vecops.language._compiler.environment import freeze
from vecops.language._compiler.operations import OpDef, snapshot, use_catalog
from vecops.language._compiler.operations.registry import OperationCatalog
from vecops.language._compiler.passes.kernel.facts import propagate_value_facts
from vecops.language._compiler.passes.manager import PassContext


def local(name, dtype="int64"):
  return I.Expr(I.ScalarType(T.DType(dtype)), "local", data=name)


def test_validated_static_abi_metadata_is_shared_with_integer_facts():
  parameters = {
    "A": T.Tensor((16, 7), (7, -1), T.float32),
    "B": T.Tensor((0,), (0,), T.float32),
    "C": T.Tensor((12, 5, 7), dtype=T.float32),
  }
  kernel = I.KernelIR(I.Block([]), parameters, {})
  expected = {"A.size(0)": 16, "A.size(1)": 7, "A.stride(0)": 7,
              "A.stride(1)": -1, "B.size(0)": 0, "B.stride(0)": 0,
              "C.size(0)": 12, "C.size(1)": 5, "C.size(2)": 7,
              "C.stride(0)": 35, "C.stride(1)": 7, "C.stride(2)": 1}
  assert abi_metadata_constants(kernel) == expected
  facts = ValueFacts.from_kernel(kernel)
  for name, value in expected.items():
    assert facts.infer(I.Expr(I.ScalarType(T.int64), "raw", data=name)).constant == value
  assert facts.infer(I.Expr(I.ScalarType(T.int64), "raw", data="A.size(2)")).constant is None


def test_static_abi_constants_exclude_observed_dynamic_and_optional_descriptors():
  dimension = T.Dynamic(lower=0, upper=128, observed=16)
  kernel = I.KernelIR(I.Block([]), {
    "A": T.Tensor((dimension,), (dimension,), T.float32),
    "B": T.Tensor((16,), dtype=T.float32) | None,
    "scalar": "int64",
  }, {})
  assert abi_metadata_constants(kernel) == {}


def binary(op, left, right, dtype=None):
  return I.Expr(I.ScalarType(T.DType(dtype or ("bool" if op in {"eq", "lt", "ge"} else left.type.dtype))), op, (left, right))


@pytest.mark.parametrize("divisor", [1, 2, 3, 16, (1 << 63) - 1])
def test_ceiling_division_bounds_include_negative_values_without_add_overflow(divisor):
  for lower, upper in [(-(1 << 63), (1 << 63) - 1), (-65, -1), (-1, 0), (0, 65), (64, 64)]:
    value = local("x")
    facts = ValueFacts({("local", "x"): IntegerFacts(lower, upper)})
    result = facts.infer(binary("ceildiv", value, I.literal(divisor)))
    assert result is not None
    assert (result.lower, result.upper) == (-(-lower // divisor), -(-upper // divisor))


@pytest.mark.parametrize("divisor", [0, -1])
def test_ceiling_division_retains_unknown_and_potentially_trapping_divisors(divisor):
  expression = binary("ceildiv", I.literal(-(1 << 63)), I.literal(divisor))
  assert ValueFacts().infer(expression) is None
  statements, _, _ = run([I.Assign("result", expression)])
  assert statements[0].value is expression


def test_division_by_a_negative_nontrapping_divisor():
  expression = binary("ceildiv", I.literal(-(1 << 63)), I.literal(-2))
  assert ValueFacts().infer(expression).constant == 1 << 62
  statements, _, _ = run([I.Assign("result", expression)])
  assert I.constant(statements[0].value) == 1 << 62


def test_dynamic_integer_products_and_quotients_keep_their_bounds():
  a, b = local("a"), local("b")
  facts = ValueFacts({("local", "a"): IntegerFacts(16, 64, 16),
                      ("local", "b"): IntegerFacts(8, 32, 8)})
  assert facts.infer(binary("mul", a, b)) == IntegerFacts(128, 2048, 128)
  assert facts.infer(binary("floordiv", a, b)) == IntegerFacts(0, 8)
  assert facts.infer(binary("ceildiv", a, b)) == IntegerFacts(1, 8)


def test_branch_refines_only_the_dominating_compatible_congruence():
  from vecops.language._compiler.backends.cpu.backend import CPUBackend

  n = T.dynamic(lower=0, upper=1024)

  @T.template
  def kernel(A: T.Tensor((n,), dtype=T.float32), Y: T.Tensor((1,), dtype=T.int64, access="output")):
    if A.shape[0] % 16 == 0:
      if A.shape[0] % 8 == 0:
        T.store(Y[0], 101)
      else:
        T.store(Y[0], 102)
    if A.shape[0] % 8 != 0:
      T.store(Y[0], 103)

  body = compute_body(CPUBackend().lower(kernel.ir, (), target="AVX512").source)
  assert "{101}" in body and "{102}" not in body and "{103}" in body


def test_positive_bounded_abi_step_reaches_hardware_preflight():
  from vecops._arm_vector_state import VectorState
  from vecops.language._compiler.backends.cpu.backend import CPUBackend

  step = T.dynamic(lower=1, upper=16)

  @T.template
  def kernel(A: T.Tensor((step, 256), dtype=T.float32)):
    with T.sme.region():
      for i in T.serial(0, 256, step, unroll=1):
        T.prefetch(A[0, i])

  lowered = CPUBackend().lower(kernel.ir, (), target="SME", options={"_vector_state": VectorState(64, 64)})
  assert "vecops::vec::prefetch" in lowered.source


def test_positive_ceiling_division_can_fold_after_a_lexical_definition():
  expression = binary("ceildiv", local("k"), I.literal(2))
  statements, _, _ = run([I.Assign("k", I.literal(64)), I.Assign("extent", expression)])
  assert I.constant(statements[1].value) == 32
  # An int64 operand narrowed by the typed helper is not mathematical int8
  # division; retain the original conversion and operation.
  narrow = binary("ceildiv", I.literal(256), I.literal(2), dtype="int8")
  assert ValueFacts().infer(narrow) is None
  statements, _, _ = run([I.Assign("narrow", narrow)])
  assert statements[0].value is narrow


def run(statements, *, catalog=None):
  kernel = I.KernelIR(I.Block(statements), {}, {})
  environment = freeze()
  if catalog is not None:
    environment = replace(environment, operations=catalog)
  context = PassContext("kernel-cleanup", {"_compiler_environment": environment})
  with use_catalog(environment.operations):
    result = propagate_value_facts(kernel, context)
  return kernel.body.statements, result, context


def loop(body, start=0, stop=64, step=32):
  return I.For("i", I.literal(start), I.literal(stop), I.literal(step), I.Block(body))


def test_same_dag_is_evaluated_at_each_program_point_and_converges():
  expression = binary("add", local("x"), I.literal(1))
  statements, result, context = run([
    I.Assign("x", I.literal(2)), I.Assign("first", expression),
    I.Assign("x", I.literal(9), declare=False), I.Assign("second", expression),
  ])
  assert result.changed
  assert [I.constant(statements[i].value) for i in (1, 3)] == [3, 10]
  with use_catalog(context.environment.operations):
    assert not propagate_value_facts(result.ir, context).changed


def test_fact_queries_include_missing_bindings_and_the_reference_namespace():
  facts = ValueFacts()
  for operation in ("local", "frozen", "raw", "symbol"):
    facts.infer(I.Expr(I.ScalarType(T.int64), operation, data="x"))
  assert facts.queried == {(operation, "x") for operation in ("local", "frozen", "raw", "symbol")}


def test_unrelated_new_ssa_declaration_preserves_shared_dag_memo():
  expression = binary("add", local("x"), I.literal(1))
  statements, _, _ = run([
    I.Assign("x", I.literal(3)), I.Assign("first", expression),
    I.Assign("unrelated", I.literal(17)), I.Assign("second", expression),
  ])
  assert I.constant(statements[1].value) == 4
  assert statements[1].value is statements[3].value


@pytest.mark.parametrize("reference", ["local", "frozen"])
def test_new_fact_invalidates_cached_missing_binding_and_failed_overflow_proof(reference):
  read = I.Expr(I.ScalarType(T.int64), "load", data=I.View("A", T.int64, (), (), I.literal(0)))
  expression = binary("add", I.Expr(I.ScalarType(T.int64), reference, data="x"), I.literal(1))
  statements, _, _ = run([
    I.Assign("x", read), I.Assign("first", expression),
    I.Assign("x", I.literal(3), declare=False), I.Assign("second", expression),
  ])
  assert statements[1].value is expression
  assert I.constant(statements[3].value) == 4


@pytest.mark.parametrize("reference", ["local", "frozen"])
def test_branch_forget_invalidates_both_mutable_reference_namespaces(reference):
  expression = binary("add", I.Expr(I.ScalarType(T.int64), reference, data="x"), I.literal(1))
  branch = I.If(local("flag", "bool"), I.Block([I.Assign("x", I.literal(9), declare=False)]), I.Block([]))
  statements, _, _ = run([
    I.Assign("x", I.literal(3)), I.Assign("first", expression), branch, I.Assign("second", expression),
  ])
  assert I.constant(statements[1].value) == 4
  assert I.constant(statements[3].value) is None


def test_boolean_facts_and_branch_writes_are_lexical():
  flag = local("flag", "bool")
  branch = I.If(flag, I.Block([I.Assign("x", I.literal(7), declare=False)]), I.Block([]))
  statements, _, _ = run([
    I.Assign("flag", I.literal(True)), I.Assign("x", I.literal(3)), branch,
    I.Assign("after", local("x")), I.Assign("still", flag),
  ])
  assert I.constant(statements[2].condition) is True
  assert statements[3].value.op == "local"
  assert I.constant(statements[4].value) is True


@pytest.mark.parametrize("start,stop,step,lower,upper,divisor,residue", [
  (0, 64, 32, 0, 32, 32, 0), (3, 20, 4, 3, 19, 4, 3),
  (20, 3, -4, 4, 20, 4, 0), (7, 8, 32, 7, 7, 32, 7),
])
def test_induction_bounds_include_all_and_only_congruent_reachable_integers(start, stop, step, lower, upper, divisor, residue):
  fact = induction_facts(loop([], start, stop, step), ValueFacts())
  assert fact == IntegerFacts(lower, upper, divisor, residue)
  assert all(fact.lower <= i <= fact.upper and i % divisor == residue for i in range(start, stop, step))


@pytest.mark.parametrize("start,stop,step", [
  (0, 0, 1), (5, 0, 2), (0, 5, -2), (0, 5, 0),
  ((1 << 63) - 2, (1 << 63) - 1, 2), (-(1 << 63) + 1, -(1 << 63), -2),
])
def test_empty_zero_step_and_exit_increment_overflow_have_no_induction_fact(start, stop, step):
  assert induction_facts(loop([], start, stop, step), ValueFacts()) is None


def test_positive_runtime_step_bounds_keep_congruence_and_check_the_exit_increment():
  step = local("step")
  facts = ValueFacts({("local", "step"): IntegerFacts(2, 6, 2)})
  statement = replace(loop([], 1, 10), step=step)
  assert induction_facts(statement, facts) == IntegerFacts(1, 9, 2, 1)
  statement = replace(loop([], (1 << 63) - 2, (1 << 63) - 1), step=step)
  assert induction_facts(statement, facts) is None


@pytest.mark.parametrize("start,stop,step", [(0, 64, 32), (32, -1, -32)])
def test_loop_congruence_and_full_panel_width_fold_locally(start, stop, step):
  index = local("i")
  end = binary("min", binary("add", index, I.literal(32)), I.literal(64))
  width = binary("sub", end, index)
  statements, _, _ = run([
    loop([I.Assign("width", width), I.Assign("aligned", binary("mod", index, I.literal(32)))], start, stop, step),
    I.Assign("outside", binary("mod", index, I.literal(32))),
  ])
  body = statements[0].body.statements
  assert I.constant(body[0].value) == 32
  assert I.constant(body[1].value) == 0
  assert statements[1].value.op == "mod"


@pytest.mark.parametrize("mutation", ["stop", "step", "i", "carried"])
def test_loop_carried_writes_and_mutable_headers_are_not_frozen(mutation):
  target = local(mutation)
  observed = binary("mod", local("i"), I.literal(32))
  body = [I.Assign("before", observed), I.Assign(mutation, binary("add", target, I.literal(1)), declare=False)]
  current = loop(body)
  if mutation in {"stop", "step"}:
    current = replace(current, **{mutation: target})
  statements, _, _ = run([I.Assign(mutation, I.literal(32)), current, I.Assign("after", target)])
  if mutation != "carried":
    assert statements[1].body.statements[0].value.op == "mod"
  assert statements[1].body.statements[1].value.op == "add"
  assert statements[2].value.op == "local"


def test_while_condition_is_not_specialized_from_initial_carried_value():
  condition = binary("lt", local("x"), I.literal(4))
  statements, _, _ = run([
    I.Assign("x", I.literal(0)),
    I.While(condition, I.Block([I.Assign("x", binary("add", local("x"), I.literal(1)), declare=False)])),
    I.Assign("after", local("x")),
  ])
  assert statements[1].condition is condition
  assert statements[2].value.op == "local"


@pytest.mark.parametrize("dtype,constant", [("int8", 127), ("uint8", 255), ("int64", (1 << 63) - 1)])
def test_cancellation_cannot_hide_intermediate_integer_overflow(dtype, constant):
  x = local("x", dtype)
  plus = binary("add", x, I.literal(1, T.DType(dtype)))
  expression = binary("sub", plus, x)
  statements, _, _ = run([I.Assign("x", I.literal(constant, T.DType(dtype))), I.Assign("result", expression)])
  assert statements[1].value.op == "sub"
  assert statements[1].value.args[0].op == "add"


@pytest.mark.parametrize("dtype", ["int8", "int64"])
def test_safe_narrow_integer_cancellation_preserves_type(dtype):
  x = local("x", dtype)
  expression = binary("sub", binary("add", x, I.literal(1, T.DType(dtype))), x)
  statements, _, _ = run([I.Assign("x", I.literal(3, T.DType(dtype))), I.Assign("result", expression)])
  assert I.constant(statements[1].value) == 1
  assert statements[1].value.type == expression.type


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int32", "uint32", "int64", "bool"])
@pytest.mark.parametrize("operation", ["local", "frozen"])
def test_unknown_auto_local_has_no_nominal_type_range(dtype, operation):
  facts = ValueFacts()
  value = I.Expr(I.ScalarType(T.DType(dtype)), operation, data="unknown")
  assert facts.infer(value) is None
  assert (operation, "unknown") in facts.queried
  assert facts.infer(I.Expr(value.type, "raw", data="abi_parameter")) is not None


@pytest.mark.parametrize("operation", ["ge", "le", "eq", "ne", "add", "sub", "mul"])
def test_unsigned_and_mixed_scalar_expressions_keep_original_operands(operation):
  unsigned = local("u", "uint64")
  expression = I.binary(operation, unsigned, I.literal(-1))
  assert ValueFacts().infer(expression) is None
  statements, _, _ = run([I.Assign("u", I.literal(0, T.uint64)), I.Assign("result", expression)])
  assert statements[1].value is expression
  assert statements[1].value.args[0] is unsigned


@pytest.mark.parametrize("reference", ["local", "frozen"])
def test_promoted_local_does_not_inherit_narrow_range_and_later_binding_invalidates_unknown(reference):
  value = I.binary("add", I.Expr(I.ScalarType(T.int8), "raw", data="x"), I.literal(1))
  local_value = I.Expr(I.ScalarType(T.int8), reference, data="y")
  comparison = I.binary("le", local_value, I.literal(127))
  statements, _, _ = run([
    I.Assign("y", value), I.Assign("before", comparison),
    I.Assign("y", I.literal(3, T.int8), declare=False), I.Assign("after", comparison),
  ])
  assert statements[1].value is comparison, "auto y executes in int64 and can equal 128"
  assert I.constant(statements[3].value) is True, "a newly established binding must invalidate the missing proof"


def test_public_scalar_frontend_comparisons_retain_existing_cpp_promotions():
  from vecops.language._compiler.frontend.parser import lower

  @T.template
  def unsigned(u: T.uint64, C: T.Tensor((1,), dtype=T.int64, access="output")):
    if u >= -1:
      T.store(C[0], 1)
    else:
      T.store(C[0], 0)

  @T.template
  def promoted(x: T.int8, C: T.Tensor((1,), dtype=T.int64, access="output")):
    y = x + 1
    if y <= 127:
      T.store(C[0], 1)
    else:
      T.store(C[0], 0)

  for template in (unsigned, promoted):
    environment = freeze()
    program = lower(template.ir, catalog=environment.operations)
    branch = program.body.statements[-1]
    original = branch.condition
    context = PassContext("kernel-cleanup", {"_compiler_environment": environment})
    with use_catalog(environment.operations):
      propagate_value_facts(program, context)
    assert program.body.statements[-1].condition is original


@pytest.mark.parametrize("payload", ["load", "broadcast_dim"])
def test_owned_data_read_or_trap_cannot_be_canceled(payload):
  definitions = dict(snapshot().definitions)
  definitions["owned_metadata"] = OpDef("owned_metadata", "metadata", may_trap=False, speculatable=True)
  catalog = OperationCatalog(definitions, "facts-owned-data")
  data = (I.Expr(I.ScalarType(T.int64), "load", data=I.View("A", T.int64, (), (), I.literal(0)))
          if payload == "load" else I.Expr(I.ScalarType(T.int64), "broadcast_dim", (I.literal(2), I.literal(3))))
  value = I.Expr(I.ScalarType(T.int64), "owned_metadata", data=data)
  expression = I.binary("sub", value, value)
  statements, _, _ = run([I.Assign("result", expression)], catalog=catalog)
  assert statements[0].value is expression


@pytest.mark.parametrize("op", ["floordiv", "mod", "broadcast_dim", "unknown"])
def test_constant_range_does_not_remove_traps_or_unknown_effects(op):
  dangerous = I.Expr(I.ScalarType(T.int64), op, (I.literal(1), I.literal(0)))
  expression = binary("min", dangerous, I.literal(-(1 << 63)))
  statements, _, _ = run([I.Assign("result", expression)])
  assert statements[0].value is expression


def test_historical_load_and_state_identity_survive_changing_index_facts():
  index = local("x")
  view = I.View("A", T.int64, (index,), (I.literal(1),), index)
  read = I.Expr(I.ScalarType(T.int64), "load", (index,), view)
  state = I.Expr(I.ScalarType(T.int64), "state_ref", data="s")
  tile = I.Expr(I.TileType(T.int64, (index,)), "fill", (index,))
  statements, _, _ = run([
    I.Assign("x", I.literal(1)), I.BindTile(read), I.BindTile(tile),
    I.Assign("x", I.literal(2), declare=False), I.Assign("read", read), I.Assign("state", state),
  ])
  assert statements[1].value is statements[4].value is read
  assert statements[2].value is tile
  assert read.args[0] is view.offset is index
  assert statements[5].value is state


@pytest.mark.parametrize("unknown", [False, True])
def test_unknown_control_and_expression_kill_facts_across_iterations(unknown):
  @dataclass(frozen=True)
  class Opaque(I.Node):
    pass

  barrier = I.Assign("opaque", I.Expr(I.ScalarType(T.int64), "opaque_mutation")) if unknown else Opaque()
  modulo = binary("mod", local("i"), I.literal(32))
  statements, _, _ = run([
    I.Assign("x", I.literal(7)),
    loop([I.Assign("before", modulo), barrier, I.Assign("after", local("x"))]),
    I.Assign("outside", local("x")),
  ])
  assert statements[1].body.statements[0].value.op == "mod"
  assert statements[1].body.statements[2].value.op == "local"
  assert statements[2].value.op == "local"


@pytest.mark.parametrize("kind", ["condition", "header", "assert", "sibling", "raw"])
def test_opaque_evaluation_never_leaves_stale_sibling_or_continuation_facts(kind):
  effect = I.Expr(I.ScalarType(T.int64), "opaque_mutation")
  if kind == "condition":
    statement = I.If(effect, I.Block([I.Assign("inside", local("x"))]), I.Block([]))
  elif kind == "header":
    statement = replace(loop([I.Assign("inside", local("x"))]), start=effect)
  elif kind == "assert":
    statement = I.Assert(effect, "opaque predicate")
  else:
    if kind == "raw":
      effect = I.Expr(I.ScalarType(T.int64), "raw", data="mutate_x()")
    statement = I.Assign("result", binary("add", effect, local("x")))
  statements, _, _ = run([I.Assign("x", I.literal(7)), statement, I.Assign("outside", local("x"))])
  assert statements[2].value.op == "local"
  if kind in {"condition", "header"}:
    assert statements[1].body.statements[0].value.op == "local"
  elif kind in {"sibling", "raw"}:
    assert statements[1].value.args[1].op == "local"


@pytest.mark.parametrize("metadata", ["address", "shape"])
def test_opaque_owned_metadata_kills_facts_without_cloning_the_read(metadata):
  effect = I.Expr(I.ScalarType(T.int64), "opaque_mutation")
  view = I.View("A", T.int64, (effect if metadata == "shape" else I.literal(1),),
                (I.literal(1),), effect if metadata == "address" else I.literal(0))
  read = I.Expr(I.ScalarType(T.int64), "load", data=view)
  statements, _, _ = run([I.Assign("x", I.literal(7)), I.Assign("read", read), I.Assign("after", local("x"))])
  assert statements[1].value is read
  assert statements[2].value.op == "local"


def test_opaque_store_address_cannot_specialize_its_value():
  effect = I.Expr(I.ScalarType(T.int64), "opaque_mutation")
  destination = I.View("C", T.int64, (), (), effect)
  store = I.Store(destination, local("x"))
  statements, _, _ = run([I.Assign("x", I.literal(7)), store, I.Assign("after", local("x"))])
  assert statements[1] is store
  assert statements[2].value.op == "local"


def test_immutable_loop_local_definition_preserves_its_safe_relation():
  end = binary("min", binary("add", local("i"), I.literal(32)), I.literal(64))
  statements, _, _ = run([loop([
    I.Assign("end", end), I.Assign("width", binary("sub", local("end"), local("i"))),
  ])])
  assert I.constant(statements[0].body.statements[1].value) == 32


def test_alias_versions_kill_transitive_recomputation_and_keep_missing_queries():
  aliases = ScalarAliases()
  assert aliases.lookup(local("end")) is None
  assert ("local", "end") in aliases.queried
  aliases.write({"i"})
  end = binary("add", local("i"), I.literal(1))
  aliases.define("end", end, aliases.dependencies(end))
  capture = binary("add", local("end"), I.literal(2))
  aliases.define("capture", capture, aliases.dependencies(capture))
  child = aliases.copy()
  assert child.lookup(local("end")) is end
  changed = child.write({"i"})
  assert changed == {(op, name) for op in ("local", "frozen") for name in ("end", "capture")}
  assert child.lookup(local("capture")) is None
  assert aliases.lookup(local("end")) is end


@pytest.mark.parametrize("where", ["straight", "branch", "while"])
def test_dependency_write_never_recomputes_an_immutable_snapshot(where):
  observed = binary("sub", local("end"), local("x"))
  update = I.Assign("x", binary("add", local("i"), I.literal(2)), declare=False)
  if where == "branch":
    update = I.If(local("flag", "bool"), I.Block([update]), I.Block([]))
  elif where == "while":
    update = I.While(local("flag", "bool"), I.Block([update]))
  statements, _, _ = run([loop([
    I.Assign("x", local("i")), I.Assign("end", binary("add", local("x"), I.literal(1))),
    I.Assign("before", observed), update, I.Assign("after", observed),
  ])])
  body = statements[0].body.statements
  assert I.constant(body[2].value) == 1
  assert I.constant(body[4].value) is None


def test_single_declaration_does_not_mean_immutable_when_reassigned():
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(1))),
    I.Assign("before", binary("sub", local("end"), local("i"))),
    I.Assign("end", binary("add", local("i"), I.literal(2)), declare=False),
  ])])
  assert I.constant(statements[0].body.statements[1].value) is None


def test_branch_local_definition_does_not_escape_its_declaration_scope():
  statements, _, _ = run([loop([
    I.If(local("flag", "bool"), I.Block([I.Assign("end", binary("add", local("i"), I.literal(1)))]), I.Block([])),
    I.Assign("after", binary("sub", local("end"), local("i"))),
  ])])
  assert I.constant(statements[0].body.statements[1].value) is None


def test_aliases_do_not_cross_loop_carried_or_explicit_induction_writes():
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(1))),
    I.Assign("before", binary("sub", local("end"), local("i"))),
    I.Assign("i", binary("add", local("i"), I.literal(1)), declare=False),
  ])])
  assert I.constant(statements[0].body.statements[1].value) is None


@pytest.mark.parametrize("dtype", ["int8", "int32", "uint64", "float32"])
def test_symbolic_alias_domain_excludes_narrow_unsigned_and_float_values(dtype):
  index = local("i", dtype)
  expression = binary("add", index, I.literal(1, T.DType(dtype)))
  statements, _, _ = run([loop([
    I.Assign("end", expression), I.Assign("width", binary("sub", local("end", dtype), index)),
  ])])
  assert I.constant(statements[0].body.statements[1].value) is None


def test_aliases_preserve_historical_read_and_owned_metadata_identity():
  index = local("end")
  view = I.View("A", T.int64, (index,), (I.literal(1),), index)
  read = I.Expr(I.ScalarType(T.int64), "load", data=view)
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(1))), I.BindTile(read), I.Assign("copy", read),
  ])])
  body = statements[0].body.statements
  assert body[1].value is body[2].value is read
  assert read.data is view and view.offset is index


def test_owned_statement_barrier_kills_scalar_and_symbolic_facts():
  definitions = dict(snapshot().definitions)
  definitions["wrapper"] = OpDef("wrapper", "metadata", may_trap=False, speculatable=True)
  catalog = OperationCatalog(definitions, "alias-owned-statement")
  effect = I.Expr(I.ScalarType(T.int64), "wrapper", data=I.Block([I.Assign("x", I.literal(9), declare=False)]))
  statements, _, _ = run([
    I.Assign("x", I.literal(3)), I.Assign("opaque", effect), I.Assign("after", local("x")),
  ], catalog=catalog)
  assert statements[1].value is effect
  assert statements[2].value.op == "local"


def test_alias_expansion_budget_counts_shared_nodes_instead_of_tree_paths():
  value = local("i")
  for _ in range(62):
    value = binary("add", value, value)
  assert ScalarAliases.bounded(value)
  value = binary("add", value, value)
  assert ScalarAliases.bounded(value)
  assert not ScalarAliases.bounded(binary("add", value, value))


def test_alias_dependency_budget_bounds_long_single_node_copy_chains(monkeypatch):
  monkeypatch.setattr(ScalarAliases, "max_dependencies", 4)
  definitions = {}
  define = ScalarAliases.define

  def record(self, name, value, dependencies):
    definitions[name] = (value, dependencies)
    return define(self, name, value, dependencies)

  monkeypatch.setattr(ScalarAliases, "define", record)
  assignments = []
  previous = local("i")
  for index in range(24):
    name = f"copy_{index}"
    assignments.append(I.Assign(name, previous))
    previous = local(name)
  statements, _, _ = run([loop(assignments)])
  assert definitions and len(definitions) < len(assignments)
  assert max(len(dependencies) for _, dependencies in definitions.values()) == 4
  assert all(value.op == "local" for value, _ in definitions.values())
  assert len(statements[0].body.statements) == len(assignments)


def test_alias_rewrites_reach_a_stable_fixed_point():
  statements, result, context = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(32))),
    I.Assign("width", binary("sub", local("end"), local("i"))),
  ])])
  assert I.constant(statements[0].body.statements[1].value) == 32
  with use_catalog(context.environment.operations):
    assert not propagate_value_facts(result.ir, context).changed


def test_new_unqueried_alias_preserves_existing_shared_dag_memo():
  observed = binary("sub", local("end"), local("i"))
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(1))), I.Assign("first", observed),
    I.Assign("unrelated", binary("add", local("i"), I.literal(2))), I.Assign("second", observed),
  ])])
  body = statements[0].body.statements
  assert I.constant(body[1].value) == 1
  assert body[1].value is body[3].value


@pytest.mark.parametrize("limit,expected", [(2, None), (3, 1)])
def test_alias_node_budget_falls_back_without_inventing_the_relation(monkeypatch, limit, expected):
  monkeypatch.setattr(ScalarAliases, "max_nodes", limit)
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(1))),
    I.Assign("width", binary("sub", local("end"), local("i"))),
  ])])
  assert I.constant(statements[0].body.statements[1].value) == expected


def test_chained_aliases_retain_all_transitive_dependency_versions():
  observed = binary("sub", local("last"), local("x"))
  statements, _, _ = run([loop([
    I.Assign("x", local("i")), I.Assign("first", binary("add", local("x"), I.literal(1))),
    I.Assign("last", binary("add", local("first"), I.literal(2))), I.Assign("before", observed),
    I.Assign("x", binary("add", local("i"), I.literal(4)), declare=False), I.Assign("after", observed),
  ])])
  body = statements[0].body.statements
  assert I.constant(body[3].value) == 3
  assert I.constant(body[5].value) is None


@pytest.mark.parametrize("start,stop,step,expected", [(32, -1, -32, 32), (0, 0, 32, None), (64, 0, 32, None)])
def test_aliases_use_only_proven_reachable_loop_domains(start, stop, step, expected):
  statements, _, _ = run([loop([
    I.Assign("end", binary("add", local("i"), I.literal(32))),
    I.Assign("width", binary("sub", local("end"), local("i"))),
  ], start, stop, step)])
  assert I.constant(statements[0].body.statements[1].value) == expected


@pytest.mark.parametrize("operation", ["floordiv", "mod", "streaming_lanes"])
def test_alias_definitions_cannot_hide_traps_or_hardware_queries(operation):
  args = () if operation == "streaming_lanes" else (I.literal(1), I.literal(0))
  value = I.Expr(I.ScalarType(T.int64), operation, args, "float32" if not args else None)
  statements, _, _ = run([I.Assign("end", value), I.Assign("after", binary("sub", local("end"), local("end")))])
  assert statements[0].value is value
  assert I.constant(statements[1].value) is None


@pytest.mark.parametrize("operation", ["raw", "symbol"])
def test_aliases_do_not_recompute_unvalidated_raw_geometry(monkeypatch, operation):
  definitions = []
  define = ScalarAliases.define

  def record(self, name, value, dependencies):
    definitions.append(name)
    return define(self, name, value, dependencies)

  monkeypatch.setattr(ScalarAliases, "define", record)
  geometry = I.Expr(I.ScalarType(T.int64), operation, data="runtime_lanes")
  statements, _, _ = run([I.Assign("captured", geometry), I.Assign("use", local("captured"))])
  assert "captured" not in definitions
  assert statements[0].value is geometry
  assert statements[1].value.op == "local"


def test_unrolled_wrapper_does_not_invent_counter_ranges_or_export_writes():
  modulo = binary("mod", local("i"), I.literal(32))
  wrapped = I.UnrolledFor(loop([I.Assign("tail", modulo)]), I.Block([I.Assign("x", I.literal(9))]))
  statements, _, _ = run([I.Assign("x", I.literal(3)), wrapped, I.Assign("after", local("x"))])
  assert statements[1].loop.body.statements[0].value is modulo
  assert statements[2].value.op == "local"


def test_uint64_bound_uses_no_signed_counter_fact():
  current = replace(loop([]), stop=I.literal(64, T.uint64))
  assert induction_facts(current, ValueFacts()) is None


def test_custom_catalog_remains_the_authority_for_purity():
  definitions = dict(snapshot().definitions)
  definitions["sub"] = replace(definitions["sub"], effects="unknown")
  catalog = OperationCatalog(definitions, "facts-unknown-sub")
  expression = binary("sub", local("x"), local("x"))
  statements, _, _ = run([I.Assign("x", I.literal(3)), I.Assign("result", expression)], catalog=catalog)
  assert statements[1].value is expression


def test_custom_pure_but_trapping_operation_cannot_be_canceled():
  definitions = dict(snapshot().definitions)
  definitions["checked"] = OpDef("checked", "metadata", effects="none", may_trap=True)
  catalog = OperationCatalog(definitions, "facts-trapping")
  checked = I.Expr(I.ScalarType(T.int64), "checked", (local("x"),))
  expression = binary("sub", checked, checked)
  statements, _, _ = run([I.Assign("x", I.literal(3)), I.Assign("result", expression)], catalog=catalog)
  assert statements[1].value.op == "sub"
  assert statements[1].value.args[0].op == "checked"


def test_default_recipe_cleanup_consumes_loop_local_facts_in_source_only_lowering():
  from vecops.language._compiler.backends.cpu.backend import CPUBackend
  from vecops.language._compiler.ir.traversal import nodes
  from vecops.language._compiler.pipeline import kernel_pipeline

  manager = kernel_pipeline()
  cleanup = next(step for step in manager.steps if getattr(step, "name", None) == "recipe-cleanup")
  names = [step.spec.name for step in cleanup.steps]
  assert names.index("propagate-value-facts") < names.index("simplify-ir")

  @T.template
  def panels(C: T.Tensor((2,), dtype=T.int64, access="output")):
    for begin in T.serial(0, 64, 32, unroll=1):
      if T.min(begin + 32, 64) - begin == 32 and begin % 32 == 0:
        T.store(C[begin // 32], 1)
      else:
        T.store(C[begin // 32], 0)

  artifact = CPUBackend().lower(panels.ir, (), target="generic")
  assert not any(isinstance(node, I.If) for node in nodes(artifact.kernel.body)), artifact.kernel.body
  stores = [node for node in nodes(artifact.kernel.body) if isinstance(node, I.Store)]
  assert stores and all(I.constant(store.value) == 1 for store in stores)


def test_default_recipe_cleanup_consumes_captured_full_span_equality():
  from vecops.language._compiler.backends.cpu.backend import CPUBackend
  from vecops.language._compiler.ir.traversal import nodes

  @T.template
  def panels(C: T.Tensor((2,), dtype=T.int64, access="output")):
    for begin in T.serial(0, 64, 32, unroll=1):
      end = T.min(begin + 32, 64)
      span = end - begin
      if span == 32:
        T.store(C[begin // 32], 1)
      else:
        T.store(C[begin // 32], -99)

  artifact = CPUBackend().lower(panels.ir, (), target="generic")
  owned = list(nodes(artifact.kernel.body))
  assert not any(isinstance(node, I.If) for node in owned)
  stores = [node for node in owned if isinstance(node, I.Store)]
  assert stores and all(I.constant(store.value) == 1 for store in stores)


def test_ownership_traversal_can_stop_at_expression_roots_without_skipping_them():
  from vecops.language._compiler.ir.traversal import nodes

  extent, argument = local("extent"), local("argument")
  expression = I.Expr(I.TileType(T.int64, (extent,)), "wrapper", (argument,))
  statement = I.Assign("result", expression)
  assert list(nodes(statement, stop=(I.Expr,))) == [statement, expression]
  assert list(nodes(statement, skip=(I.Expr,))) == [statement]
  visited = list(nodes(statement))
  assert extent in visited and argument in visited


def test_opaque_region_checks_scale_with_shared_expression_roots(monkeypatch):
  from vecops.language._compiler.passes.kernel import facts as implementation

  original = implementation.nodes
  visits = []
  def observed(value, *args, **kwargs):
    for node in original(value, *args, **kwargs):
      if isinstance(node, I.Expr):
        visits.append(node)
      yield node
  monkeypatch.setattr(implementation, "nodes", observed)
  value = local("input")
  statements = []
  for index in range(48):
    value = binary("add", value, value)
    statements.append(I.Assign("result_" + str(index), value))
  result, _, _ = run([loop(statements, stop=1, step=1)])
  assert result[0].body.statements[-1].value is value
  # Count ownership visits rather than timing: shared DAG tails must not be
  # expanded independently through every enclosing statement.
  assert len(visits) < 48 * 12


def test_stopped_expression_still_accounts_for_opaque_type_metadata_in_a_loop():
  effect = I.Expr(I.ScalarType(T.int64), "opaque_mutation")
  view = I.View("A", T.int64, (effect,), (I.literal(1),), I.literal(0))
  read = I.Expr(I.TileType(T.int64, (effect,)), "load", data=view)
  statements, _, _ = run([
    I.Assign("x", I.literal(7)), loop([I.Assign("read", read)], stop=1, step=1),
    I.Assign("after", local("x")),
  ])
  assert statements[1].body.statements[0].value is read
  assert statements[2].value.op == "local"


@pytest.mark.parametrize("a,b", [(0, 1), (64, 2), (-9, 2), (9, -2), (-9, -2), (-(1 << 63), 2), ((1 << 63) - 1, 2)])
@pytest.mark.parametrize("strong", [False, True])
def test_integer_ceiling_division_constructor_folds_exact_metadata(a, b, strong):
  left, right = (I.literal(v, dtype=T.int64 if strong else None) for v in (a, b))
  expression = I.binary("ceildiv", left, right)
  assert expression.op == "literal"
  assert expression.type == I.ScalarType(T.int64, weak=not strong)
  assert expression.data == a // b + (a % b != 0)


@pytest.mark.parametrize("dtype,a,b", [
  ("int64", -(1 << 63), -1), ("int64", 9, 0),
  ("int8", -128, -1), ("uint64", (1 << 63) + 1, 2), ("float32", 1.5, 2.0),
])
def test_cleanup_retains_traps_and_unmodeled_ceildiv_conversions(dtype, a, b):
  from vecops.language._compiler.passes.kernel.cleanup import simplify_ir

  expression = I.Expr(I.ScalarType(T.DType(dtype)), "ceildiv", tuple(I.literal(v, dtype=T.DType(dtype)) for v in (a, b)))
  kernel = I.KernelIR(I.Block([I.Assign("result", expression)]), {}, {})
  simplify_ir(kernel, PassContext("kernel-cleanup"))
  assert kernel.body.statements[0].value is expression


def test_cleanup_does_not_evaluate_unselected_ceildiv_trap():
  from vecops.language._compiler.passes.kernel.cleanup import simplify_ir

  bad = I.Expr(I.ScalarType(T.int64), "ceildiv", (I.literal(-(1 << 63)), I.literal(-1)))
  selected = I.literal(7, dtype=T.int64)
  expression = I.Expr(selected.type, "where", (I.literal(False), bad, selected))
  kernel = I.KernelIR(I.Block([I.Assign("result", expression)]), {}, {})
  simplify_ir(kernel, PassContext("kernel-cleanup"))
  assert kernel.body.statements[0].value is selected


def test_cleanup_revisits_a_mutated_child_of_an_unchanged_statement():
  from vecops.language._compiler.passes.kernel.cleanup import simplify_ir

  child = I.Block([I.Assign("result", I.literal(7))])
  branch = I.If(local("condition", "bool"), child, I.Block([]))
  kernel = I.KernelIR(I.Block([branch]), {}, {})
  context = PassContext("kernel-cleanup", iteration_cache={})

  assert not simplify_ir(kernel, context).changed
  child.statements.append(I.Assert(I.literal(True), "already checked"))
  assert kernel.body.statements[0] is branch
  assert simplify_ir(kernel, context).changed
  assert len(child.statements) == 1


@pytest.mark.parametrize("dtype,a,b", [
  ("int8", 9, 2), ("int32", 64, 2), ("uint64", 9, 2),
  ("uint64", (1 << 63) + 1, 2), ("float32", 1.5, 2.0),
  ("int64", -(1 << 63), -1), ("int64", 9, 0),
])
def test_ceildiv_constructor_retains_unmodeled_types_and_traps(dtype, a, b):
  left, right = (I.literal(v, dtype=T.DType(dtype)) for v in (a, b))
  expression = I.binary("ceildiv", left, right)
  assert expression.op == "ceildiv"
  assert expression.type == I.ScalarType(T.DType(dtype))
  assert expression.args == (left, right)


def test_operation_fold_guard_is_frozen_and_prevents_host_evaluation():
  from vecops.language._compiler.operations import register_operation, unregister_operation

  calls = []

  def fold(a, b):
    calls.append((a, b))
    return a // b

  def positive(arguments):
    return arguments[1].data > 0

  def negative(arguments):
    return arguments[1].data < 0

  name = "facts-test-guarded-fold"
  register_operation(OpDef(name, "arithmetic", arity=2, fold=fold, fold_guard=positive))
  try:
    first = snapshot()
    with use_catalog(first):
      assert I.binary(name, I.literal(6), I.literal(2)).data == 3
      retained = I.binary(name, I.literal(6), I.literal(0))
      assert retained.op == name and calls == [(6, 2)]
    unregister_operation(name)
    register_operation(OpDef(name, "arithmetic", arity=2, fold=fold, fold_guard=negative))
    second = snapshot()
    assert first.fingerprint != second.fingerprint
    assert first.get(name).fold_guard is positive and second.get(name).fold_guard is negative
    with use_catalog(first):
      assert I.binary(name, I.literal(6), I.literal(2)).data == 3
  finally:
    unregister_operation(name)


def test_operation_fold_guard_requires_both_callable_contracts():
  from vecops.language._compiler.operations import register_operation

  with pytest.raises(ValueError, match="fold_guard requires callable"):
    register_operation(OpDef("facts-test-invalid-guard", "arithmetic", fold_guard=lambda _: True))
  with pytest.raises(ValueError, match="fold_guard requires callable"):
    register_operation(OpDef("facts-test-invalid-guard", "arithmetic", fold=lambda a, b: a + b, fold_guard=True))
