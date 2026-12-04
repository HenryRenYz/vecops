# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Prove dense SIMD induction accesses before memory/vector legalization.

Only clipped unit-step logical indices over the complete rank-one view are
recognized. Arbitrary indices, masks and offset ranges keep indexed checks;
physical stride remains a memory-planner concern (load/store or gather).
"""

from dataclasses import fields, replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.loops import trivial_true
from ...ir.traversal import children, nodes, walk
from ...operations import Trait
from ..manager import register_pass


@register_pass("normalize-simd-access", after=("expression-cse",), before=("normalize-iteration-regions",))
def normalize_simd_access(ir, context):
  def visit(block):
    for loop in block.statements:
      for child in children(loop):
        visit(child)
      if not isinstance(loop, I.For) or loop.kind not in {"simd", "parallel"}:
        continue
      definitions = {s.target: s.value for s in nodes(loop.body) if isinstance(s, I.Assign) and s.declare}
      changed = {s.target for s in nodes(loop.body) if isinstance(s, I.Assign) and not s.declare}
      memo = {}
      metadata = set()
      catalog = context.environment.operations
      for s in loop.body.statements:
        if (
          isinstance(s, I.Assign)
          and s.declare
          and s.value.type.dtype == DT.int64
          and all(
            catalog.get(e).effects == "none"
            and not catalog.has(e, Trait.REDUCTION)
            and (not catalog.has(e, Trait.REFERENCE) or e.data == loop.target or e.data in metadata)
            for e in walk(s.value)
          )
        ):
          metadata.add(s.target)

      def expand(e, definitions=definitions, changed=changed):
        if e.op == "frozen" and e.data in definitions and e.data not in changed:
          return expand(definitions[e.data])
        return replace(e, args=tuple(expand(a) for a in e.args))

      def project(view, index, loop=loop, expand=expand):
        if len(view.shape) != 1 or not I.same_expr(view.shape[0], loop.stop) or I.constant(loop.start) != 0:
          return None
        if index.op != "arange" or len(index.type.shape) != 1:
          return None
        start, width = expand(index.args[0]), expand(index.type.shape[0])
        expected = I.binary(
          "min", loop.step, I.binary("sub", loop.stop, I.Expr(I.ScalarType(DT.int64), "local", data=loop.target))
        )
        if start.op != "local" or start.data != loop.target or not I.same_expr(width, expected):
          return None
        offset = I.binary("add", view.offset, I.binary("mul", start, view.strides[0]))
        root = view.region
        region = None
        if root is not None:
          axis = root.axes[0]
          # A nested clipped view has exact physical coordinates but its
          # requested window cannot be used as a partition certificate.
          if root.clipped[axis]:
            return None
          starts, widths = list(root.starts), list(root.widths)
          exact = list(root.exact_starts if root.exact_starts is not None else root.starts)
          steps = I.literal(root.steps[axis])
          starts[axis] = I.binary("add", starts[axis], I.binary("mul", start, steps))
          exact[axis] = I.binary("add", exact[axis], I.binary("mul", start, steps))
          widths[axis] = I.binary("mul", width, steps)
          region = replace(root, starts=tuple(starts), widths=tuple(widths), exact_starts=tuple(exact))
        return replace(view, shape=(width,), offset=offset, region=region)

      def rewrite(value, memo=memo, metadata=metadata, definitions=definitions, project=project):
        if isinstance(value, I.Expr):
          if id(value) not in memo:
            if value.op == "frozen" and value.data in metadata:
              memo[id(value)] = rewrite(definitions[value.data])
              return memo[id(value)]
            args, typ, data = rewrite(value.args), rewrite(value.type), rewrite(value.data)
            # An unchanged read belongs to its original lexical BindTile.
            # Cloning it while traversing a later SIMD loop makes that
            # historical capture disappear from the final use graph.
            result = value if args is value.args and typ is value.type and data is value.data else replace(
              value, args=args, type=typ, data=data
            )
            if result.op == "gather" and len(result.args) == 3:
              view = project(result.data, result.args[0])
              if view is not None:
                mask, other = result.args[1:]
                memory_args = () if I.constant(mask) is True and I.constant(other) == 0 else (mask, other)
                result = replace(result, op="load", args=memory_args, data=view)
            memo[id(value)] = result
          return memo[id(value)]
        if isinstance(value, tuple):
          items = tuple(rewrite(v) for v in value)
          return value if all(a is b for a, b in zip(items, value)) else items
        if isinstance(value, I.Block):
          return I.Block([rewrite(v) for v in value.statements])
        if isinstance(value, I.IndexedStore) and len(value.indices) == 1 and (
          value.unique
          or len(value.destination.strides) == 1
          and I.constant(value.destination.strides[0]) not in {None, 0}
        ):
          # Exact unit-step SIMD induction is injective even without a user
          # hint. A known nonzero physical stride preserves that property;
          # unknown/overlapping layouts keep their ordered indexed fallback.
          (index,) = value.indices
          view = project(value.destination, index)
          if view is not None:
            return I.Store(view, rewrite(value.value), rewrite(value.mask), vector_extent=index.type.tag)
        if isinstance(value, I.Node):
          changes = {f.name: rewrite(getattr(value, f.name)) for f in fields(value)}
          return value if all(item is getattr(value, name) for name, item in changes.items()) else replace(
            value, **changes
          )
        return value

      loop.body.statements = [
        s
        for s in rewrite(loop.body).statements
        if not isinstance(s, I.Assert) or not trivial_true(expand(s.condition))
        if not isinstance(s, I.Assign) or s.target not in metadata
      ]

  visit(ir.body)
  return ir
