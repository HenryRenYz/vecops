# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Sparse metadata and fixed-point invalidation contracts."""

from dataclasses import replace
from types import SimpleNamespace

import vecops.language as T
from vecops.language._compiler import ir as I
from vecops.language._compiler import pipeline
from vecops.language._compiler.analysis import affine
from vecops.language._compiler.analysis.facts import ScalarAliases, ValueFacts
from vecops.language._compiler.passes.kernel.incremental import CleanupWorklist, FactWorklist
from vecops.language.types import TensorType


def test_shared_affine_diamond_is_linear_in_nodes():
  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  value = x
  for _ in range(40):
    value = I.binary("add", value, value)
  terms, rest = affine.affine(value, {"x"}, {})
  assert terms == {"x": 1 << 40} and I.constant(rest) == 0
  with affine.metadata_queries():
    numbers = affine._metadata_query.get()["numbers"]
    assert numbers.linear(value) == (0, {numbers.number(x): (x, 1 << 40)})
    assert len(numbers.forms) == 41
    assert I.constant(affine.canonical_integer(I.binary("sub", value, value))) == 0


def test_sparse_projection_preserves_dependent_domains_and_literal_provenance():
  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  y = replace(x, data="y")
  expression = I.binary("sub", x, I.binary("mul", I.literal(2), y))
  with affine.metadata_queries():
    numbers = affine._metadata_query.get()["numbers"]
    for high in (7, 5, 7):
      bounds = {"x": (I.literal(1), I.literal(high)), "y": (I.literal(-2), I.literal(3))}
      assert I.constant(affine.interval_endpoint(expression, bounds, upper=True)) == high + 4
      assert I.constant(affine.interval_endpoint(expression, bounds, upper=False)) == -5
    bounds["y"] = (x, x)
    assert numbers.project(expression, bounds, True) is None
    assert I.constant(affine.interval_endpoint(expression, bounds, upper=True)) == -1
    assert numbers.linear(I.binary("mul", x, y)) is None
    assert numbers.linear(I.binary("add", x, I.literal(3, dtype=T.int64))) is None
    assert numbers.linear(I.binary("add", I.binary("mul", x, I.literal((1 << 63) - 1)), x)) is None
    assert numbers.project(replace(x, op="frozen"), bounds, True) is None


def test_cleanup_checks_abi_hidden_owners_and_convergence():
  hidden = [I.literal(1)]
  inner = I.Block([I.Assign("k", I.Expr(I.ScalarType(T.int64), "custom", data=hidden))])
  root = I.Block([I.If(I.literal(True), inner, I.Block([]))])
  ir = I.KernelIR(root, {"a": TensorType((2,), (1,), T.float32)}, {})
  work = CleanupWorklist()
  work.finish(ir, False)
  assert not work.unchanged(ir)
  work.finish(ir, True)
  assert work.unchanged(ir)
  hidden[0] = I.literal(2)
  assert not work.unchanged(ir)
  work.finish(ir, True)
  inner.statements = [I.Assign("k", I.literal(3))]
  assert not work.unchanged(ir)
  work.finish(ir, True)
  ir.parameters["a"] = replace(ir.parameters["a"], optional=True)
  assert not work.unchanged(ir)
  ir.bindings["b"] = I.Expr(I.ScalarType(T.int64), "opaque", data={})
  work.finish(ir, True)
  assert not work.unchanged(ir)


def test_fact_worklist_invalidates_ancestors_incoming_versions_and_shared_programs():
  yes, no = I.Block([]), I.Block([])
  root = I.Block([I.If(I.literal(True), yes, no)])
  work = FactWorklist()
  scope = SimpleNamespace(facts=ValueFacts({}), aliases=ScalarAliases(), floating={})
  blocks = (root, yes, no)
  owned = set(map(id, blocks))
  assert work.begin(root, (), [], owned)
  for body in blocks:
    assert not work.enter(body, scope)
  yes.statements.append(I.Assign("k", I.literal(3)))
  assert work.begin(root, (), [], owned)
  assert not work.enter(root, scope)
  assert not work.enter(yes, scope)
  assert work.enter(no, scope)
  scope.aliases.write({"k"})
  assert not work.enter(no, scope)
  assert not work.begin(root, (), [], owned | {-1})
  root.statements.append(I.If(I.literal(False), no, yes))
  assert not work.begin(root, (), [], owned)


def test_incremental_is_exclusive_to_builtin_default_pipeline():
  default = pipeline.kernel_pipeline()
  assert default._cleanup_worklist is CleanupWorklist
  assert pipeline.kernel_pipeline([])._cleanup_worklist is None
  registry = list(pipeline.registered_passes())
  registry[0] = replace(registry[0], callback=lambda ir, context: ir)
  assert pipeline.kernel_pipeline(_registry_snapshot=registry)._cleanup_worklist is None


def test_replaced_arithmetic_contract_disables_direct_projection():
  from vecops.language._compiler.operations import current, use_catalog

  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  expr = I.binary("add", x, I.literal(4))
  baseline = current()
  definitions = dict(baseline.definitions)
  definitions["add"] = replace(definitions["add"], fold_guard=lambda operands: False)
  with affine.metadata_queries():
    outer = affine._metadata_query.get()["numbers"]
    assert outer.linear(expr) is not None
    with use_catalog(replace(baseline, definitions=definitions)), affine.metadata_queries(reuse=True):
      inner = affine._metadata_query.get()["numbers"]
      assert inner.linear(expr) is None
    assert affine._metadata_query.get()["numbers"] is outer


def test_fact_worklist_tracks_statement_list_also_referenced_as_metadata():
  work = FactWorklist()
  scope = SimpleNamespace(facts=ValueFacts({}), aliases=ScalarAliases(), floating={})
  shared = [I.Assign("x", I.literal(1))]
  root = I.Block(shared)
  owned = {id(root)}
  assert work.begin(root, (), [shared, shared], owned)
  assert not work.enter(root, scope)
  root.statements = list(shared)
  assert work.begin(root, (), [root.statements, shared], owned)
  assert work.enter(root, scope)
  shared.clear()
  assert work.begin(root, (), [root.statements, shared], owned)
  assert not work.enter(root, scope)


def test_proof_projects_missing_bindings_alias_rhs_and_lexical_writes():
  from vecops.language._compiler.analysis.facts import IntegerFacts
  from vecops.language._compiler.analysis.scalar_proofs import ScalarProofs
  from vecops.language._compiler.operations import current

  memo = ScalarProofs(current())
  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  y = replace(x, data="y")
  expr = I.binary("add", x, I.literal(1))
  scope = SimpleNamespace(facts=ValueFacts(), aliases=ScalarAliases())
  calls = []

  def compute(value):
    calls.append(value)
    return scope.facts.bindings.get(("local", "y" if scope.aliases.lookup(x) else "x"))

  def run():
    return memo.query(expr, scope, compute)

  assert run() is None
  scope.facts.bindings["local", "noise"] = IntegerFacts(3, 5)
  assert run() is None and len(calls) == 1
  scope.facts.bindings["local", "x"] = IntegerFacts(1, 8)
  assert run() == IntegerFacts(1, 8)
  scope.aliases.define("x", y, scope.aliases.dependencies(y))
  assert run() is None
  scope.facts.bindings["local", "y"] = IntegerFacts(4, 7)
  assert run() == IntegerFacts(4, 7)
  scope.facts.bindings["local", "y"] = IntegerFacts(4, 4)
  assert run() == IntegerFacts(4, 4)
  scope.aliases.write({"y"})
  assert run() == IntegerFacts(1, 8)
  assert len(calls) == 5
  frozen = replace(x, op="frozen")
  token = memo.key(frozen, scope.facts, scope.aliases)
  scope.facts.bindings["local", "x"] = IntegerFacts(1, 2)
  assert token != memo.key(frozen, scope.facts, scope.aliases)
  # Mutable descriptors never enter a projected scalar proof.
  assert memo.key(replace(expr, data=[]), scope.facts, scope.aliases) is None


def test_partition_scope_reuses_only_matching_equalities_and_bounds():
  from vecops.language._compiler.analysis.facts import IntegerFacts
  from vecops.language._compiler.backends.cpu.partitions import _Scope

  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  expr = I.binary("mul", x, I.literal(7))
  root = _Scope({})
  assert root.normalize(expr) is None
  root.bind("x", IntegerFacts(1, 2))
  assert root.range(expr) == (7, 14)
  assert not root.prove_equal(expr, I.literal(7))
  child = root.copy()
  child.refine(I.binary("lt", x, I.literal(2)))
  assert child.prove_equal(expr, I.literal(7))
  assert not root.prove_equal(expr, I.literal(7))
  child.bind("x", IntegerFacts(2, 2))
  assert child.prove_equal(expr, I.literal(14))
  child.forget({"x"})
  assert child.normalize(expr) is None


def test_projected_predicates_preserve_direction_and_dependent_bounds():
  from vecops.language._compiler.analysis.constraints import IterationConstraints

  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  y = replace(x, data="y")
  context = SimpleNamespace(regions={})
  for hi in (2, 1, 5, 2):
    bounds = {"x": (I.literal(0), I.literal(hi)), "y": (x, I.binary("add", x, I.literal(1)))}
    with affine.metadata_queries(context=context):
      domain = IterationConstraints(bounds)
      condition = I.binary("le", y, I.literal(2))
      expected = True if hi == 1 else None
      assert domain.predicate(condition) is expected
      assert domain.predicate(I.binary("gt", y, I.literal(2))) is (False if hi == 1 else None)


def test_replicated_proofs_preserve_aliases_and_free_names(monkeypatch):
  from vecops.language._compiler.analysis.constraints import IterationConstraints

  calls = []
  derive = IterationConstraints._derive_sufficient

  def trace(self, condition, **kwargs):
    calls.append(condition)
    return derive(self, condition, **kwargs)

  monkeypatch.setattr(IterationConstraints, "_derive_sufficient", trace)
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  j = replace(i, data="j")
  with affine.metadata_queries(context=SimpleNamespace(regions={})):
    for var in (i, j):
      domain = IterationConstraints({var.data: (I.literal(0), I.literal(4))})
      assert I.constant(domain.sufficient(I.binary("lt", var, I.literal(5)))) is True
    assert len(calls) == 1
    assert domain.predicate(I.binary("lt", j, I.literal(4))) is None
    free = IterationConstraints({})
    assert I.constant(free.sufficient(I.binary("eq", i, i))) is True
    assert free.predicate(I.binary("eq", i, j)) is None
    for var in (i, j):
      result = IterationConstraints({}).sufficient(I.binary("lt", var, I.literal(5)))
      assert result.args[0].data == var.data


def test_indexed_rewrite_preserves_order_sharing_and_revalidates_edits():
  from vecops.language._compiler.ir.traversal import rewrite_expressions
  from vecops.language._compiler.passes.kernel.uses import UseIndex

  x, y = I.literal(1), I.literal(2)
  shared = I.Expr(x.type, "neg", (x,))
  parent = I.Expr(x.type, "add", (shared, shared))
  untouched = I.Assign("stable", y)
  branch = I.Block([I.Assign("a", shared)])
  root = I.Block([I.If(I.literal(True), branch, I.Block([])), I.Assign("b", parent), untouched])
  ir = I.KernelIR(root, {}, {})
  index = UseIndex()
  context = SimpleNamespace(uses=index)
  assert index.refresh(root)
  visited = []

  def substitute(current, original):
    visited.append(original)
    return y if original is x else current

  rewrite_expressions(ir, substitute, context=context, with_original=True)
  updated = branch.statements[0].value
  assert updated.args == (y,) and root.statements[1].value.args == (updated, updated)
  assert root.statements[2] is untouched
  assert visited == [root.statements[0].condition, x, shared, parent, y]
  # Another pass mutates a child list under the original parent.
  branch.statements[:] = [I.Assign("z", x)]
  assert index.refresh(root)
  assert shared not in index.users and index.order[1] is x
  visited.clear()
  rewrite_expressions(ir, substitute, context=context, operation="literal", with_original=True)
  assert branch.statements[0].value is y and updated not in visited
  branch.statements.clear()
  assert index.refresh(root) and x not in index.users
  assert not index.refresh(I.Block([I.If(I.literal(True), branch, branch)]))


def test_use_index_rejects_mutable_descriptors_and_keeps_ownership_separate():
  from vecops.language._compiler.ir.traversal import rewrite_expressions
  from vecops.language._compiler.passes.kernel.uses import UseIndex

  x, y = I.literal(1), I.literal(2)
  hidden = [x]
  subject = I.Expr(x.type, "opaque", (x,), hidden)
  ir = I.KernelIR(I.Block([I.Assign("a", subject)]), {}, {})
  index = UseIndex()
  assert index.immutable(x) and not index.immutable(subject)
  rewrite_expressions(ir, lambda value: y if value is x else value, context=SimpleNamespace(uses=index))
  changed = ir.body.statements[0].value
  assert changed.args == (y,) and changed.data is hidden and hidden[0] is x
  assert list(index.direct_expressions(hidden)) == [x]
  hidden[0] = y
  assert list(index.direct_expressions(hidden)) == [y]


def test_recipe_rebinds_formals_recreates_blocks_and_guards_specialization():
  from vecops.language._compiler.frontend.recipe import expand

  catalog = object()
  builds = []

  def stage(x, y, *, prefix="a", identity="body", ops=catalog, zero=0., length=32):
    def build():
      builds.append(identity)
      return x, [I.If(I.literal(True), I.Block([I.Assign("a", y)]), I.Block([]))]

    return expand(SimpleNamespace(identity=identity), (x, y), {"z": zero}, {}, ops, prefix, None, length, build)

  x, y = I.literal(3), I.literal(3)
  first = stage(x, x)
  first[1][0].body.statements.clear()
  second = stage(y, y)
  assert len(builds) == 1
  assert second[0] is y and second[1][0].body.statements[0].value is y
  assert stage(x, y)[1][0].body.statements[0].value is y
  assert len(builds) == 2
  for change in ({"prefix": "b"}, {"identity": "new"}, {"zero": -0.}, {"length": 64}, {"ops": object()}):
    stage(x, x, **change)
  assert len(builds) == 7
  opaque = []
  stage(opaque, x)
  stage(opaque, x)
  assert len(builds) == 9


def test_use_index_rolls_back_suffix_including_duplicate_edges():
  from vecops.language._compiler.passes.kernel.uses import UseIndex

  x = I.literal(1)
  shared = I.Expr(x.type, "add", (x, x))
  a, b = I.Assign("a", x), I.Assign("b", shared)
  block = I.Block([a, b])
  index = UseIndex()
  assert index.refresh(block)
  original = index.users[x]
  assert original == [shared, shared]
  for statements in ([a], [a, b, b], [b, a], [], [a, b]):
    block.statements[:] = statements
    fresh = UseIndex()
    assert index.refresh(block) and fresh.refresh(block)
    if statements == [a]:
      assert index.users[x] is original and not original
    for name in ("order", "users", "sites", "operations"):
      assert getattr(index, name) == getattr(fresh, name)
  assert not index.immutable(I.Expr(x.type, "raw", data=I.Block([a])))


def test_library_recipe_rechecks_source_and_capture_even_with_identical_stat(tmp_path):
  import importlib.util
  import os

  from vecops.language._compiler.frontend.helpers import expand_helper
  from vecops.language._compiler.operations import snapshot

  path = tmp_path / "recipe.py"
  source = "@T.func\ndef add(x):\n  return x + offset + 1\n"
  path.write_text(source)
  stamp = path.stat()
  spec = importlib.util.spec_from_file_location("vecops.language._library.example", path)
  module = importlib.util.module_from_spec(spec)
  module.offset, module.T = 2, T
  spec.loader.exec_module(module)

  def result():
    value, _ = expand_helper(module.add, (I.literal(4),), catalog=snapshot(), prefix="test")
    return I.constant(value)

  assert result() == result() == 7
  module.offset = 3
  assert result() == 8
  path.write_text(source.replace("+ 1", "+ 2"))
  os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
  assert result() == 9


def test_liveness_rechecks_hidden_lists_and_detached_blocks():
  from vecops.language._compiler.passes.kernel.cleanup import dead_code_elimination
  from vecops.language._compiler.passes.kernel.uses import UseIndex
  from vecops.language._compiler.passes.manager import PassContext

  index = UseIndex()
  context = PassContext("kernel-cleanup", uses=index)
  value = I.literal(1)
  hidden = [I.Expr(value.type, "local", data="x")]
  condition = I.Expr(I.ScalarType(T.bool_), "custom", data=hidden)
  branch = I.Block([I.Assign("x", value)])
  empty = I.Block([])
  other = I.Block([I.If(I.literal(True), empty, I.Block([]))])
  root = I.Block([I.If(condition, branch, other)])
  ir = I.KernelIR(root, {}, {})
  assert not dead_code_elimination(ir, context).changed
  sibling = index.live[id(other)]
  # Equal contents but a new expression object. DCE also uses identity for
  # capture liveness, so the old node must disappear from the live set.
  previous = index.live[id(root)]
  hidden[0] = replace(hidden[0])
  assert not dead_code_elimination(ir, context).changed
  assert index.live[id(root)] is not previous
  hidden.clear()
  empty.statements.append(I.If(I.Expr(condition.type, "local", data="x"), I.Block([]), I.Block([])))
  assert not dead_code_elimination(ir, context).changed
  empty.statements.clear()
  assert dead_code_elimination(ir, context).changed
  assert not branch.statements and index.live[id(other)] is sibling
  hidden.append(I.Expr(value.type, "local", data="x"))
  root.statements[:] = [I.Assign("x", value)]
  assert dead_code_elimination(ir, context).changed and not root.statements


def test_fact_scan_rejects_external_owners_and_retracts_nested_writes():
  from vecops.language._compiler.passes.kernel.facts import propagate_value_facts
  from vecops.language._compiler.passes.kernel.uses import UseIndex
  from vecops.language._compiler.passes.manager import PassContext

  index = UseIndex()
  context = PassContext("kernel-cleanup", uses=index, iteration_cache={"incremental": True})
  condition = I.Expr(I.ScalarType(T.bool_), "local", data="flag")
  child = I.Block([I.Assign("x", I.literal(1))])
  root = I.Block([I.If(condition, child, I.Block([]))])
  ir = I.KernelIR(root, {}, {})
  propagate_value_facts(ir, context)
  previous = index.fact_scan
  assert previous is not None
  child.statements = list(child.statements)
  propagate_value_facts(ir, context)
  assert index.fact_scan is previous
  work = context.regions[FactWorklist]
  assert work.writes[id(child)] == {"x"}
  child.statements.clear()
  propagate_value_facts(ir, context)
  assert work.writes[id(child)] == set()
  witness = index.fact_scan
  payload = []
  child.statements.append(I.Assign("z", replace(condition, op="custom", data=payload)))
  propagate_value_facts(ir, context)
  assert index.fact_scan is witness
  payload.append(I.Block([]))
  assert not propagate_value_facts(ir, context).changed


def test_relation_rebinds_guard_and_tracks_transitive_scope(monkeypatch):
  from vecops.language._compiler.analysis.constraints import IterationConstraints, local_references

  derive = IterationConstraints._derive_sufficient
  calls = []

  def trace(self, condition, **kwargs):
    calls.append(tuple(self.bounds))
    return derive(self, condition, **kwargs)

  def query(prefix, stop, unrelated, kind="local"):
    i = I.Expr(I.ScalarType(T.int64), "local", data=prefix + "i")
    j = replace(i, data=prefix + "j")
    limit = replace(i, op=kind, data=prefix + "limit")
    domain = IterationConstraints({
      i.data: (I.literal(0), I.literal(stop)),
      "other": (I.literal(0), I.literal(unrelated)),
      j.data: (I.literal(0), i),
    })
    return domain.sufficient(I.binary("lt", j, limit))

  monkeypatch.setattr(IterationConstraints, "_derive_sufficient", trace)
  context = SimpleNamespace(regions={})
  with affine.metadata_queries(context=context):
    assert local_references(query("a", 4, 6)) == {"alimit"}
  with affine.metadata_queries(context=context):
    assert local_references(query("b", 4, 99)) == {"blimit"}
    assert calls == [("ai", "aj")]
    assert I.constant(query("b", 4, -1)) is True  # empty even on the axis omitted above
    assert len(calls) == 1
    assert local_references(query("a", 5, 6)) == {"alimit"}
    assert len(calls) == 2
    for kind in ("frozen", "symbol", "raw"):
      query("a", 4, 6, kind)
    assert len(calls) == 5
    query("b", 4, 6, "raw")
    assert len(calls) == 6  # ABI spellings are never renamed


def test_scalar_projection_tracks_missing_reads_and_rejects_effects():
  from vecops.language._compiler.analysis.facts import IntegerFacts
  from vecops.language._compiler.analysis.scalar_proofs import ScalarInputs
  from vecops.language._compiler.operations import current

  inputs = ScalarInputs(current())
  x = I.Expr(I.ScalarType(T.int64), "frozen", data="x")
  facts = ValueFacts()
  key = inputs.projection(x, facts)
  assert key is not None and facts.queried == {("local", "x"), ("frozen", "x")}
  for kind in ("local", "frozen"):
    changed = ValueFacts({(kind, "x"): IntegerFacts(0, 1)})
    assert inputs.projection(replace(x), changed) != key
  assert inputs.projection(replace(x, op="raw", data="side_effect()"), facts) is None
  assert inputs.projection(replace(x, op="opaque"), facts) is None
  assert inputs.projection(replace(x, data=1), facts) is None


def test_preflight_reuses_folds_but_never_lexical_access_checks():
  import pytest
  from vecops.language._compiler.analysis.facts import IntegerFacts
  from vecops.language._compiler.backends.cpu.hardware import _MetadataFolds, _preflight
  from vecops.language._compiler.operations import current

  inputs = _MetadataFolds(current(), {}, None)

  def plan(high, available=("i",)):
    i = I.Expr(I.ScalarType(T.int64), "local", data="i")
    region = I.HardwareRegion("sme", I.Block([I.Assert(I.binary("lt", i, I.literal(6)), "guard")]))
    facts = ValueFacts({("local", "i"): IntegerFacts(0, high)} if high is not None else {})
    result = _preflight(region, inputs, available=available, facts=facts, ambient=None)
    assert ("local", "i") in facts.queried
    return result

  assert not plan(4).checks
  assert len(plan(9).checks) == 1
  assert len(plan(None).checks) == 1
  count = len(inputs.folds)
  assert count and not plan(4).checks and len(inputs.folds) == count
  with pytest.raises(TypeError, match="unavailable metadata"):
    plan(9, available=())
