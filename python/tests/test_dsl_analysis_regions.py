# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Region-local analysis keys, IR changes, and checked workspace specialization."""

from dataclasses import replace

import vecops.language as T
from vecops.language._compiler import ir as I
from vecops.language._compiler.analysis import affine
from vecops.language._compiler.backends.cpu.cpp.workspace import WorkspaceEmitter
from vecops.language._compiler.environment import registry_fingerprint
from vecops.language._compiler.ir.traversal import declarations
from vecops.language._compiler.passes.manager import PassContext


def test_structural_keys_preserve_namespaces_effects_and_endpoint_order():
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  with affine.metadata_queries():
    state = affine._metadata_query.get()
    number = state["numbers"].number
    assert number(i) == number(replace(i))
    assert len({number(replace(i, op=op)) for op in ("raw", "symbol", "local", "frozen")}) == 4
    assert number(I.literal(1)) != number(I.literal(1, dtype=T.int64))
    for op in ("load", "cached_value", "unknown"):
      opaque = I.Expr(i.type, op, data=(i,))
      expr = I.Expr(i.type, "add", (opaque, i))
      assert number(expr) != number(replace(expr))
    cycle = I.Expr(i.type, "add")
    object.__setattr__(cycle, "args", (cycle, cycle))
    assert number(cycle) == id(cycle)
    with affine.metadata_queries(reuse=True):
      assert affine._metadata_query.get() is state
      for hi in (7, 7, 11):
        bounds = {"i": (I.literal(0), I.literal(hi)), "j": (I.literal(1), I.literal(2))}
        assert I.constant(affine.interval_endpoint(replace(i), bounds, upper=True)) == hi
        assert I.constant(affine.interval_endpoint(replace(i), bounds, upper=False)) == 0
      before = len(state["interval"])
      affine.interval_endpoint(i, dict(reversed(bounds.items())), upper=True)
      assert len(state["interval"]) > before
  assert affine._metadata_query.get() is None


def test_statement_index_checks_nested_replacements_even_under_same_root():
  context = PassContext("kernel")
  first = I.Assign("first", I.literal(2))
  body = I.Block([first])
  root = I.Block([I.If(I.literal(True), body, I.Block([]))])
  index = declarations(root, context)
  assert declarations(root, context) is index
  second = replace(first, target="second")
  body.statements[0] = second
  assert declarations(root, context) == (second,)
  body.statements.clear()
  assert not declarations(root, context)
  assert declarations(I.Block([first]), context) == (first,)


def test_static_scratch_checks_each_prefix_and_preserves_guarded_traps():
  emitter = WorkspaceEmitter()
  def count(*dimensions, guards=()):
    return emitter.scratch_size(tuple(I.literal(n) for n in dimensions), guards)
  assert I.constant(count(8, 64, 2)) == 1024
  assert I.constant(count(0, 1 << 62, 4)) == 0
  assert count(1 << 62, 4, 0).op == "checked_shape"
  assert count(0, -1).op == "checked_shape"
  assert count(0, 1 << 63).op == "checked_shape"
  assert I.constant(count(-1, guards=((I.literal(False), True),))) == 0
  active = I.Expr(I.ScalarType(T.bool_), "local", data="active")
  guarded = count(-1, guards=((active, True),))
  assert guarded.op == "where" and guarded.args[1].op == "checked_shape"


def test_pass_registry_identity_stable_across_region_creation():
  before = registry_fingerprint()
  with affine.metadata_queries():
    assert registry_fingerprint() == before
  assert registry_fingerprint() == before


def test_statement_index_includes_owned_programs():
  hidden = I.Assign("writer", I.literal(1))
  block = I.Block([hidden])
  wrapper = I.Expr(I.ScalarType(T.int64), "extension", data=block)
  outer = I.Assign("outer", wrapper)
  body = I.Block([outer])
  context = PassContext("kernel")
  assert declarations(body, context) == (outer, hidden)
  block.statements.clear()
  assert declarations(body, context) == (outer,)


def test_declaration_witness_follows_hidden_lists_and_new_statement_owners():
  context = PassContext("kernel")
  first = I.Assign("left", I.literal(1))
  second = replace(first, target="right")
  left, right = I.Block([first]), I.Block([second])
  hidden = []
  outer = I.Assign("outer", I.Expr(first.value.type, "extension", data=(hidden,)))
  root = I.Block([outer])

  def check(*expected):
    sites = declarations(root, context)
    assert len(sites) == 1 + len(expected)
    assert all(a is b for a, b in zip(sites, (outer, *expected)))
    assert declarations(root, context) is sites

  check()
  hidden.append(left)
  check(first)
  hidden[0] = right
  check(second)
  hidden.extend([left, right])
  check(second, first)
  hidden.pop(0)
  check(first, second)
  left.statements = [first]
  check(first, second)
  equal = replace(first)
  left.statements[0] = equal
  check(equal, second)
  hidden.clear()
  check()


def test_declaration_witness_does_not_trust_extension_node_fields():
  from dataclasses import dataclass

  @dataclass
  class Wrapper(I.Node):
    program: I.Block

  context = PassContext("kernel")
  site = I.Assign("x", I.literal(1))
  wrapper = Wrapper(I.Block([site]))
  root = I.Block([wrapper])
  assert declarations(root, context) == (site,)
  wrapper.program = I.Block([])
  assert declarations(root, context) == ()


def test_numeric_projection_keeps_transitive_endpoints_and_full_keys():
  from vecops.language._compiler.analysis.constraints import IterationConstraints

  literal = I.literal
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  j, k = replace(i, data="j"), replace(i, data="k")
  bounds = {
    "i": (literal(2), literal(6)), "unused": (literal(4), literal(1)),
    "j": (i, I.binary("add", i, literal(3))), "k": (j, I.binary("add", j, literal(2))),
  }
  with affine.metadata_queries():
    state = affine._metadata_query.get()
    assert I.constant(affine.interval_endpoint(k, bounds, upper=True)) == 11
    assert I.constant(affine.interval_endpoint(k, bounds, upper=False)) == 2
    keys = {tuple(entry[0] for entry in domain) for subject, domain, _ in state["interval"]
            if subject == state["numbers"].number(k)}
    assert tuple(bounds) in keys and ("i", "j", "k") in keys
    assert IterationConstraints(bounds).empty()
    bounds["unused"] = (literal(1), literal(4))
    bounds["i"] = (literal(1), literal(3))
    assert not IterationConstraints(bounds).empty()
    assert I.constant(affine.interval_endpoint(k, bounds, upper=True)) == 8


def test_numeric_projection_handles_namespaces_and_rejects_unsafe_domains():
  i = I.Expr(I.ScalarType(T.int64), "local", data="i")
  raw = replace(i, op="raw")
  symbol = replace(i, op="symbol")
  pair = I.literal(1), I.literal(3)
  with affine.metadata_queries():
    bounds = {"i": pair, ("raw", "i"): (I.literal(4), I.literal(5)), ("symbol", "i"): (I.literal(6), I.literal(7))}
    for value, expected in ((i, 3), (raw, 5), (symbol, 7)):
      assert I.constant(affine.interval_endpoint(value, bounds, upper=True)) == expected
    dag = affine._metadata_query.get()["dag"]
    number = affine._metadata_query.get()["numbers"].number

    def project(value, domain):
      key = tuple((name, number(lo), number(hi)) for name, (lo, hi) in domain.items())
      return dag.project_bounds(value, domain, key, clamps=number(value) in affine._metadata_query.get()["numbers"].clamps)

    assert project(replace(i, op="frozen"), bounds) == {"i": pair}
    assert project(i, {"j": (i, i), "i": pair}) is None
    assert project(i, {"i": (i, i), "j": pair}) is None
    assert project(i, {"i": pair, "j": (replace(i, op="load"), i)}) is None
    clamp = I.Expr(i.type, "max", (I.literal(3), I.literal(2)))
    assert project(clamp, bounds) is None
    assert I.constant(affine.simplify_ordered(clamp, bounds)) == 3


def test_declaration_witness_keeps_both_edges_to_an_aliased_list():
  ctx = PassContext("kernel")
  site = I.Assign("x", I.literal(1))
  original = [site]
  child = I.Block(original)
  wrapper = I.Assign("result", I.Expr(site.value.type, "extension", data=(child, original)))
  root = I.Block([wrapper])
  index = declarations(root, ctx)
  child.statements = list(original)
  assert declarations(root, ctx) is index
  original.append(replace(site, target="y"))
  assert declarations(root, ctx) == (wrapper, site, original[-1])
  child.statements.clear()
  assert declarations(root, ctx) == declarations(root)


def test_structure_index_tracks_repeated_stores_and_shared_writers():
  from vecops.language._compiler.ir.traversal import structure_index

  context = PassContext("kernel")
  writer = I.Assign("shared", I.literal(1))
  view = I.View("tile", T.int64, (), (), I.literal(0), owned=True)
  store = I.Store(view, I.literal(2))
  nested = I.Block([writer, store])
  body = I.Block([I.If(I.literal(True), nested, nested)])
  index = structure_index(body, context)
  assert index.writes == ("shared",) and not index.private_store_pairs
  nested.statements.append(store)
  assert structure_index(body, context).private_store_pairs
  nested.statements[:] = [replace(writer, target="other"), replace(store, destination=replace(view, owned=False)), store]
  updated = structure_index(body, context)
  assert updated.writes == ("other",) and not updated.private_store_pairs


def test_projection_cache_separates_domains_directions_and_numbering_regions():
  from vecops.language._compiler.analysis.constraints import IterationConstraints

  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  positive = IterationConstraints({"x": (I.literal(2), I.literal(4))})
  negative = IterationConstraints({"x": (I.literal(-4), I.literal(-2))})
  for op, answer in (("gt", True), ("lt", False), ("ge", True)):
    with affine.metadata_queries():
      condition = I.binary(op, replace(x), I.literal(0))
      assert positive.predicate(condition) is answer
      assert negative.predicate(replace(condition)) is not answer
      assert positive.predicate(replace(condition)) is answer
      assert positive.predicate(I.binary("le", x, I.literal(3))) is None


def test_unchanged_sibling_survives_pass_but_not_in_place_rewrite():
  from vecops.language._compiler.ir.traversal import _local_structure, structure_index

  ctx = PassContext("kernel")
  lhs, rhs = (I.Block([I.Assign(name, I.literal(1))]) for name in ("x", "y"))
  body = I.Block([I.If(I.literal(True), lhs, rhs)])
  assert structure_index(body, ctx).writes == ("x", "y")
  entries = ctx.regions[_local_structure]
  left, right = entries[id(lhs)], entries[id(rhs)]
  ctx.analyses.clear()
  lhs.statements[0] = replace(lhs.statements[0], target="z")
  index = structure_index(body, ctx)
  assert index.writes == ("z", "y")
  assert entries[id(lhs)] is not left and entries[id(rhs)] is right
  rhs.statements[:] = [replace(rhs.statements[0])]
  assert structure_index(body, ctx).declarations[-1] is rhs.statements[0]
  assert entries[id(rhs)] is not right


def test_pass_shared_pure_interval_keeps_scope_and_direction():
  ctx = PassContext("kernel")
  x = I.Expr(I.ScalarType(T.int64), "local", data="x")
  domain = {"x": (I.literal(-2), I.literal(4))}
  with affine.metadata_queries(context=ctx):
    assert I.constant(affine.interval_endpoint(x, domain, upper=True)) == 4
    pool = affine._metadata_query.get()["pool"]
    assert pool["interval"]
  ctx.analyses.clear()
  with affine.metadata_queries(context=ctx):
    assert affine._metadata_query.get()["pool"] is pool
    assert I.constant(affine.interval_endpoint(replace(x), domain, upper=False)) == -2
    domain["x"] = I.literal(6), I.literal(9)
    assert I.constant(affine.interval_endpoint(replace(x), domain, upper=True)) == 9
  with affine.metadata_queries(context=PassContext("kernel")):
    assert affine._metadata_query.get()["pool"] is not pool
