# SPDX-FileCopyrightText: 2026 HenryRenYz and vecops contributors
# SPDX-License-Identifier: MIT
"""One metadata-only pointwise selection rule for discovery and real binding."""

import os
from dataclasses import dataclass
from typing import Any
from weakref import ReferenceType

from . import _int_scalar, _pointwise, _reduction

_INPLACE = frozenset({"aten::add_", "aten::sub_", "aten::mul_", "aten::div_",
                       "aten::copy_", "aten::fill_"})


@dataclass(frozen=True, slots=True)
class DiscoveredSelection:
  session: ReferenceType
  execution: Any
  instructions: list
  instruction_count: int
  policy: tuple
  registry: tuple
  kernels: tuple[dict, dict]

  def matches(self, session, execution, instructions, policy, registry):
    return (session is not None and self.session() is session and self.execution is execution
            and self.instructions is instructions and self.instruction_count == len(instructions)
            and self.policy == policy and self.registry == registry)


def tape_policy(parallelism, vector_token, borrow_outputs):
  return (parallelism, vector_token, borrow_outputs,
          os.environ.get("VECOPS_GRAPH_SHORT_REDUCTION", "1"),
          os.environ.get("VECOPS_GRAPH_INTEGER_SCALARS", "1"))


def select_tape(tape, execution, parallelism, vector_token, borrow_outputs):
  from ._replay import _Ref

  def metadata(ref):
    return execution.tensors[ref.id].metadata

  escaping = ({tensor.storage_id for tensor in execution.tensors.values() if tensor.escapes}
              if not borrow_outputs else set())
  kernels, pointwise, aliases = {}, {}, {}
  for ordinal, instruction in enumerate(tape.instructions):
    output = instruction.result
    if not isinstance(output, _Ref):
      continue
    schema = instruction.function._schema
    if schema.name not in _INPLACE and execution.tensors[output.id].storage_id in escaping:
      continue
    selected = select_kernel(schema, instruction.arguments, output, metadata,
                             parallelism, vector_token, kernels=kernels)
    if selected is not None:
      compiled, left, right, target, alpha, inplace = selected
      pointwise[ordinal] = (compiled, left, right, target, alpha)
      if inplace:
        aliases[ordinal] = (output, target)
  return pointwise, aliases


def select_kernel(schema, arguments, result, metadata, parallelism, vector_token, *, kernels=None):
  """Select the existing source kernel without allocating or binding storage."""
  inplace = schema.name in _INPLACE
  reduction = (
    _reduction.select(schema, arguments, result, metadata)
    if os.environ.get("VECOPS_GRAPH_SHORT_REDUCTION", "1") != "0"
    else None
  )
  integer = (
    _int_scalar.select(schema, arguments, result, metadata)
    if os.environ.get("VECOPS_GRAPH_INTEGER_SCALARS", "1") != "0"
    else None
  )
  selected = (
    (31, integer[0], integer[0], integer[1])
    if integer is not None
    else (30, reduction, reduction, 0.0)
    if reduction is not None
    else _pointwise.select(schema, arguments, result, metadata)
  )
  if selected is None:
    return None
  code, a, b, alpha = selected
  output = arguments[0] if inplace else result
  am, bm, om = metadata(a), metadata(b), metadata(output)
  if any(m.device != "cpu" or (m.shape and m.shape[-1] != 1 and m.strides[-1] != 1) for m in (am, bm, om)):
    return None
  if not (
    _pointwise.contiguous_layout(om.shape, om.strides)
    or (schema.name == "aten::copy_" and _pointwise.nonoverlapping_layout(om.shape, om.strides))
  ):
    return None
  if code == 31:
    factory = _int_scalar.kernel
    spec = (am.shape, am.strides, om.shape, om.strides, parallelism, vector_token)
  elif code == 30:
    factory = _reduction.kernel
    spec = (
      am.shape,
      am.strides,
      am.dtype.removeprefix("torch."),
      om.shape,
      om.strides,
      om.dtype.removeprefix("torch."),
      parallelism,
      vector_token,
    )
  else:
    factory = _pointwise.kernel
    spec = (
      code,
      am.shape or (1,),
      am.strides or (1,),
      am.dtype.removeprefix("torch."),
      bm.shape or (1,),
      bm.strides or (1,),
      bm.dtype.removeprefix("torch."),
      om.shape or (1,),
      om.strides or (1,),
      om.dtype.removeprefix("torch."),
      parallelism,
      vector_token,
    )
  if kernels is None:
    compiled = factory(*spec)
  else:
    # Kernel factories re-attest the compiler pipeline on entry. A single
    # graph's selection pass uses one policy, and only immutable geometry and
    # specialization belong in this memo. The tensor references stay local
    # to each instruction.
    key = (factory, spec)
    if (compiled := kernels.get(key)) is None:
      compiled = kernels[key] = factory(*spec)
  return compiled, a, b, output, alpha, inplace
