# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Checked ABI binding for source-level packing algorithms, without loop printing."""

from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.effects import ValueEffects
from ...analysis.physical_reads import physical_reads
from ...analysis.scoped_geometry import ScopedGeometry
from ...analysis.view_footprints import reindex_bounded_view
from ...frontend.helpers import expand_helper
from ...ir.matmul import packed_contract
from ...ir.traversal import children, nodes, rewrite_expressions, walk_unique
from ...passes.manager import PassResult, register_pass

AMX_STORAGE = frozenset({DT.int8, DT.uint8, DT.float16, DT.bfloat16, DT.int16, DT.uint16})


def resolve_packed_formats(ir, target):
  """Resolve the stored format independently of the consumer's compute recipe."""
  features = target.matrix_features

  def resolve(dtype, format_):
    if format_ != "auto":
      return format_
    if "HAS_SME" in features:
      return "sme"
    if "HAS_AMX_TILE" in features and dtype in AMX_STORAGE:
      return "amx"
    return "dense"

  def descriptor(packed):
    if not isinstance(packed, I.PackedView):
      return packed
    format_ = resolve(packed.view.dtype, packed.format)
    if format_ == "amx" and packed.view.dtype not in AMX_STORAGE:
      raise TypeError("AMX packing requires a supported 8-bit or 16-bit storage dtype")
    if packed.streaming_bytes is not None and format_ != "sme":
      raise TypeError("packed_view streaming_bytes is valid only for SME storage")
    return packed if format_ == packed.format else replace(packed, format=format_)

  def expr(value):
    if value.op == "packing_panel_width":
      dtype, format_ = value.data
      match resolve(dtype, format_):
        case "amx":
          return I.literal(16, DT.int64)
        case "sme":
          lane_dtype = dtype if dtype.itemsize == 8 else DT.float32
          lanes = I.Expr(I.ScalarType(DT.int64), "streaming_lanes", data=lane_dtype)
          return I.binary("mul", I.literal(2), lanes)
        case "dense":
          return I.literal(1, DT.int64)
        case _:
          raise TypeError("unknown packed panel format")
    if value.op in {"packing_size", "packing_offset"}:
      dtype, format_, *extra = value.data
      concrete = resolve(dtype, format_)
      if concrete != format_:
        return replace(value, data=(dtype, concrete, *extra))
    return value

  return rewrite_expressions(ir, expr, rewrite_owned=descriptor)


def packed_operands(*values):
  seen = set()
  for value in values:
    if value is None:
      continue
    for node in walk_unique(value):
      if node.op == "packed_load" and id(node.data) not in seen:
        seen.add(id(node.data))
        yield node.data


def packed_validation_key(condition, geometry):
  """Identify the same physical storage check within one execution scope."""
  view = condition.data
  return (
    view.storage, view.dtype,
    tuple(map(geometry.number, view.shape)), tuple(map(geometry.number, view.strides)),
    geometry.number(view.offset), tuple(map(geometry.number, condition.args)),
  )


@register_pass("cpu-expand-packing-recipes", after="cpu-expand-dot-recipes", before="fuse-elementwise")
def expand_packing_recipes(ir, context):
  from ...._library.packing import pack_amx, pack_generic, pack_sme

  environment, serial = context.environment, 0
  statements = tuple(nodes(ir.body))
  if not any(isinstance(statement, I.Pack) for statement in statements):
    return PassResult(ir, changed=False)
  current_read, disjoint = physical_reads(ir, environment.operations)
  geometry = ScopedGeometry(ir)
  # Dot recipes have already exposed native owners. Keep online B-packing
  # scratch out of their large compute frame, while standalone pack kernels
  # retain inline register transforms and their original call overhead.
  compute_helpers = None
  if any(isinstance(statement, I.HardwareRegion) and statement.kind == "amx" for statement in statements):
    from ...._library.amx_matmul import _pack_b_fringe, _pack_b_full, _pack_b_full_k
    from ...frontend.capture import capture

    compute_helpers = {
      capture(helper.function, inline=helper.inline).identity: capture(helper.function, inline=False)
      for helper in (_pack_b_full, _pack_b_full_k, _pack_b_fringe)
    }

  def visit(block):
    nonlocal serial
    output = []
    for index, statement in enumerate(block.statements):
      for child in children(statement):
        visit(child)
      if not isinstance(statement, I.Pack):
        output.append(statement)
        continue
      serial += 1
      source, packed = statement.source, statement.destination
      view = packed.view
      target = environment.codegen_target
      format_ = packed.format
      native = (format_ == "sme" and "HAS_SME" in target.matrix_features
                or format_ == "amx" and "HAS_AMX_TILE" in target.matrix_features)
      original = source
      if native and any(I.constant(v) is None for v in packed.shape):
        scope = geometry.at(block, index)
        effects = ValueEffects(environment.operations, scope.value_facts(geometry.bindings))
        shape = tuple(scope.exact_extent(v, effects) if I.constant(v) is None else v for v in packed.shape)
        if any(a is not b for a, b in zip(shape, packed.shape)) and scope.same_extents(packed.shape, source.type.shape):
          packed = replace(packed, shape=shape)
          source = I.Expr(replace(source.type, shape=shape), "identity", (source,))
      count, contract = packed_contract(packed, output=True)
      output.append(contract)
      # Bind only the required prefix. Excess caller capacity is untouched.
      flat = reindex_bounded_view(view, (count,), (I.literal(1),))
      helper = pack_sme if native and format_ == "sme" else pack_amx if native else pack_generic
      keywords = {"side": packed.side} if native else {"side": packed.side, "format": packed.format}
      if native:
        producer = original
        # AMX consumes the logical producer and uses this view only to choose
        # traversal. A cast changes lane values, not which axis is contiguous.
        if format_ == "amx" and original.op == "cast":
          producer = original.args[0]
        raw = producer.data if producer.op == "load" and not producer.args else None
        if format_ == "sme" and raw is not None and raw.dtype != source.type.dtype:
          raw = None
        keywords["raw"] = raw
        if format_ == "amx":
          if raw is not None and disjoint(raw, view):
            keywords["proven_disjoint"] = True
            # Slice before converting a current physical read. Same-type
            # packs already have a normal register-layout path.
            keywords["direct_read"] = (
              packed.side == "B" and raw.dtype != source.type.dtype and not producer.type.mask
              and (original is producer or original.data is None and producer.type.dtype == raw.dtype)
              and current_read(original, block, index)
            )
        else:
          # Currentness protects historical contents. The pack still
          # needs a separate non-overlap proof for its own destination.
          safe = I.literal(False)
          if raw is not None and current_read(original, block, index):
            safe = (I.literal(True) if disjoint(raw, view)
                    else I.Expr(I.ScalarType(DT.bool_), "view_disjoint", data=(raw, flat)))
          keywords["raw_safe"] = safe
      _, generic = expand_helper(
        helper,
        (source, flat),
        keyword_arguments=keywords,
        catalog=environment.operations,
        prefix=f"dsl_pack_{serial}",
        helper_overrides=compute_helpers if native and format_ == "amx" else None,
      )
      output.extend(generic)
    block.statements = output

  resolve_packed_formats(ir, environment.codegen_target)
  visit(ir.body)
  if serial:
    ir.diagnostics.append(f"staged {serial} packed-layout recipe(s) from DSL library")
  return PassResult(ir, changed=bool(serial))
