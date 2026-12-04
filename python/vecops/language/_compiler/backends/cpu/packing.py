# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""Checked ABI binding for source-level packing algorithms, without loop printing."""

from dataclasses import replace

from .... import _dtype as DT
from ... import ir as I
from ...analysis.view_footprints import reindex_bounded_view
from ...frontend.helpers import expand_helper
from ...ir.traversal import children, nodes, rewrite_expressions, walk_unique
from ...passes.manager import PassResult, register_pass
from ...analysis.physical_reads import physical_reads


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


def packed_contract(packed, *, output=False):
  """Describe the same physical bounds for producers and all readers."""
  spatial, reduction = packed.shape if packed.side == "A" else packed.shape[::-1]
  typ = I.ScalarType(DT.int64)
  count = I.Expr(typ, "packing_size", (spatial, reduction), (packed.view.dtype, packed.format))
  args = (count,) if packed.streaming_bytes is None else (count, packed.streaming_bytes)
  check = I.Expr(I.ScalarType(DT.bool_), "packed_storage_valid", args, packed.view)
  direction = "output" if output else "input"
  return count, I.Assert(check, f"packed {direction} buffer too small or invalid storage layout")


@register_pass("cpu-expand-packing-recipes", after="cpu-expand-dot-recipes", before="fuse-elementwise")
def expand_packing_recipes(ir, context):
  from ...._library.packing import pack_amx, pack_generic, pack_sme

  environment, serial = context.environment, 0
  statements = tuple(nodes(ir.body))
  current_read, disjoint = physical_reads(ir, environment.operations)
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
      count, contract = packed_contract(packed, output=True)
      output.append(contract)
      # Bind only the required prefix. Excess caller capacity is untouched.
      flat = reindex_bounded_view(view, (count,), (I.literal(1),))
      target = environment.codegen_target
      format_ = packed.format
      native = (format_ == "sme" and "HAS_SME" in target.matrix_features
                or format_ == "amx" and "HAS_AMX_TILE" in target.matrix_features)
      helper = pack_sme if native and format_ == "sme" else pack_amx if native else pack_generic
      keywords = {"side": packed.side} if native else {"side": packed.side, "format": packed.format}
      if native:
        keywords["raw"] = (
          source.data
          if source.op == "load" and not source.args and source.type.dtype == source.data.dtype
          else None
        )
        if format_ == "sme":
          # Currentness protects historical contents. The pack still
          # needs a separate non-overlap proof for its own destination.
          raw = keywords["raw"]
          safe = I.literal(False)
          if raw is not None and current_read(source, block, index):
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
